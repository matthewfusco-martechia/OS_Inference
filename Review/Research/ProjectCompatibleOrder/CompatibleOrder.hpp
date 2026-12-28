#pragma once
// Offline, single-lane A/B research reference. No model, tokens or KV data.
#include "OscillaProjectBudget.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace compatible {
using std::size_t;
constexpr uint64_t limit = 2560ull << 20, reserve = 2560ull * 46080;
constexpr uint32_t outputs = 64, step = 2048;
constexpr size_t window = 8;
inline void require(bool ok, const char* detail) {
    if (!ok) throw std::invalid_argument(detail);
}

// Nonzero host handles in order: owner, project, checkpoint, execution
// profile, grant generation and never-reused batch. No prompt-derived ACL.
using Scope = std::array<uint64_t, 6>;
struct Grant {
    Scope scope;
    uint32_t cap;
    uint16_t live; // authorization for each current independent request
};
struct Ticket {
    Scope scope;
    uint32_t id, slot, n, verifiedRows;
    // Host-interned identity after exact public ID comparison through cap.
    // The same nonzero handle may never identify two different sequences.
    uint64_t publicId;
    bool verified, independent;
    bool operator==(const Ticket& b) const {
        return scope == b.scope && id == b.id && slot == b.slot && n == b.n &&
               verifiedRows == b.verifiedRows && publicId == b.publicId &&
               verified == b.verified && independent == b.independent;
    }
};
using Pair = std::array<Ticket, 2>;
using Ready = std::vector<Ticket>;

inline void validate(const Grant& g, const Ticket& t) {
    require(std::find(g.scope.begin(), g.scope.end(), 0) == g.scope.end() &&
            t.scope == g.scope && t.id < 16 && (g.live & (1u << t.id)) &&
            t.slot == t.id % 2 && t.independent, "invalid or revoked grant");
    require((g.cap == 6144 || g.cap == 30660) && t.verified && t.publicId &&
            t.verifiedRows == g.cap && g.cap < t.n && t.n <= 131072 - outputs,
            "unverified prefix or prompt");
}
inline void validate(const Grant& g, const Pair& pair) {
    for (const auto& t : pair) validate(g, t);
    require(pair[0].slot != pair[1].slot, "same private slot");
}
inline uint32_t width(uint32_t n) {
    require(step < n && n < 131072, "invalid prompt length");
    const uint32_t positions = n - 1, pieces = (positions + step - 1) / step;
    return (positions + pieces - 1) / pieces;
}

struct Hold {
    uint64_t prefix, tails, paused;
    bool operator==(const Hold& b) const {
        return prefix == b.prefix && tails == b.tails && paused == b.paused;
    }
};
struct Request {
    OscProjectBudget cost;
    bool fits;
};
inline Request budget(OscProjectWork work, uint32_t n, uint32_t out, Hold h, uint32_t rows = 0) {
    const OscProjectBudgetInput in{limit, reserve, h.prefix, h.tails, h.paused, 16384,
                                   n, out, rows, work == OSC_KV_CREATE ? rows : 0, work};
    OscProjectBudget b{};
    const bool ok = osc_project_budget(&in, &b);
    require(b.required_bytes && ok == (b.required_bytes <= limit), "invalid budget geometry");
    return {b, ok};
}
inline Hold prior() {
    // A separate existing chat is charged throughout, even across releases.
    const auto p = budget(OSC_KV_CHAT, 41, outputs, {});
    require(p.fits, "prior chat cannot fit");
    return {0, p.cost.tail_bytes, 0};
}
struct Forecast {
    uint32_t rows, hit;
    Request seed, receiver, retry;
    Hold seedHeld, finalHeld;
};
inline Forecast forecast(const Grant& g, const Pair& p) {
    validate(g, p);
    const uint32_t w = width(p[0].n), rows = g.cap / w * w;
    const uint32_t hit = w == width(p[1].n) && p[0].publicId == p[1].publicId ? rows : 0;
    const auto first = budget(OSC_KV_CREATE, p[0].n, outputs, prior(), rows);
    require(first.fits, "seed cannot fit");
    const Hold held{first.cost.candidate_bytes, prior().tails + first.cost.tail_bytes, 0};
    const auto second = budget(OSC_KV_RUN, p[1].n, outputs, held, hit);
    if (second.fits)
        return {rows, hit, first, second, {}, held, {held.prefix, held.tails + second.cost.tail_bytes, 0}};
    // No allocation on refusal. A full private retry is conditional on owner release.
    const auto retry = budget(OSC_KV_RUN, p[1].n, outputs, prior());
    require(retry.fits, "private retry cannot fit");
    return {rows, 0, first, second, retry, held, {0, prior().tails + retry.cost.tail_bytes, 0}};
}

namespace detail {
struct Work {
    uint32_t total{}, hits{}, denied{};
    std::array<uint32_t, 16> before{};
};
inline Work score(const Grant& g, const Ready& jobs) {
    Work score;
    for (size_t i = 0; i < jobs.size(); i += 2) {
        const auto& a = jobs.at(i);
        const auto& b = jobs.at(i + 1);
        const auto f = forecast(g, {a, b});
        score.before.at(a.id) = score.total;
        score.total += a.n;
        score.before.at(b.id) = score.total;
        score.total += b.n - f.hit;
        score.hits += f.hit > 0;
        score.denied += !f.receiver.fits;
    }
    return score;
}
} // namespace detail

// The caller commits the returned entire disjoint group. No other overtaker
// can pass any displaced request. On invalidation discard the unserved plan.
inline Ready blocked(const Grant& g, const Ready& jobs) {
    require(jobs.size() >= 2 && jobs.size() <= window && jobs.size() % 2 == 0, "window");
    uint32_t seen = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& t = jobs[i];
        validate(g, t);
        require(!(seen & (1u << t.id)) && (!i || t.slot != jobs[i-1].slot), "order");
        seen |= 1u << t.id;
    }
    Ready best{jobs[0], jobs[1]};
    if (forecast(g, {jobs[0], jobs[1]}).receiver.fits) return best;
    uint32_t savings = 0;
    for (size_t n = 4; n <= jobs.size(); n += 2) {
        Ready group(jobs.begin(), jobs.begin() + n);
        const auto old = detail::score(g, group);
        std::rotate(group.begin() + 1, group.end() - 1, group.end());
        if (!forecast(g, {group[0], group[1]}).hit) continue;
        const auto now = detail::score(g, group);
        if (now.hits <= old.hits || now.denied > old.denied ||
            now.total + savings >= old.total) continue;
        if (std::any_of(group.begin(), group.end(), [&](const Ticket& t) {
                return now.before[t.id] > old.before[t.id] + 2 * step;
            })) continue;
        savings = old.total - now.total;
        best = group; // strict improvement keeps the shorter group on a tie
    }
    return best;
}

// This gate models one pair on a trusted host. Receipts describe real,
// owner-confirmed events in the intended use. The CPU fixture simulates them.
struct Publication {
    Pair pair;
    uint32_t rows, chunk;
    bool immutable;
};
enum class Owned { seed, both, receiver };
struct Release {
    Pair pair;
    Owned delivered;
    bool authorized;
    Hold after;
};
struct Chat {
    uint64_t owner;
    uint32_t n, out;
    bool authorized;
};
enum class Action { drain, chat, noCapacity, create, receive, refused, retry, owner, busy, done };
struct Decision {
    Action action;
    uint64_t required = 0;
    uint32_t shared = 0;
};
class Gate {
    enum class Phase { fresh, creating, sealed, denied, released, receiving, retrying, both, single, done };
    const Pair pair;
    const Forecast f;
    Phase phase = Phase::fresh;
    Hold held = prior();
    bool invalidated = false;
    void recheck(const Grant& g) {
        require(!invalidated, "discard invalidated pair");
        invalidated = true;
        validate(g, pair);
        invalidated = false;
    }
public:
    Gate(const Grant& g, const Pair& p) : pair(p), f(forecast(g, p)) {}
    Gate(const Gate&) = delete;
    Gate& operator=(const Gate&) = delete;
    Hold expected() const { return held; }

    // Chat priority is an admission decision. A host must reserve it, drain,
    // and restore the reported holds before any further background dispatch.
    Decision poll(const Grant& g, bool drained, Hold observed, const Chat* chat = nullptr) {
        recheck(g);
        if (!drained) return {Action::drain};
        require(observed == held, "unexpected branch or reservation");
        if (chat) {
            require(chat->authorized && chat->owner == g.scope[0], "private chat permission");
            const auto req = budget(OSC_KV_CHAT, chat->n, chat->out, observed);
            return {req.fits ? Action::chat : Action::noCapacity, req.cost.required_bytes};
        }
        switch (phase) {
        case Phase::fresh:
            phase = Phase::creating;
            held.paused = f.seed.cost.extra_bytes;
            return {Action::create, f.seed.cost.required_bytes, f.rows};
        case Phase::sealed:
            if (!f.receiver.fits) {
                phase = Phase::denied;
                return {Action::refused, f.receiver.cost.required_bytes};
            }
            held.paused = f.receiver.cost.extra_bytes;
            phase = Phase::receiving;
            return {Action::receive, f.receiver.cost.required_bytes, f.hit};
        case Phase::released:
            held.paused = f.retry.cost.extra_bytes;
            phase = Phase::retrying;
            return {Action::retry, f.retry.cost.required_bytes};
        case Phase::denied: case Phase::both: case Phase::single:
            return {Action::owner};
        case Phase::done: return {Action::done};
        default: return {Action::busy};
        }
    }
    void publish(const Grant& g, const Publication& p) {
        recheck(g);
        require(phase == Phase::creating && p.pair == pair && p.immutable &&
                p.rows == f.rows && p.chunk == width(pair[0].n), "invalid seed publication");
        held = f.seedHeld;
        phase = Phase::sealed;
    }
    void commit(const Grant& g, const Pair& p) {
        recheck(g);
        require((phase == Phase::receiving || phase == Phase::retrying) && p == pair, "invalid commit");
        held = f.finalHeld;
        phase = phase == Phase::receiving ? Phase::both : Phase::single;
    }
    void release(const Grant& g, const Release& r) {
        recheck(g);
        require(r.authorized && r.pair == pair && r.after == prior() &&
                ((phase == Phase::denied && r.delivered == Owned::seed) ||
                 (phase == Phase::both && r.delivered == Owned::both) ||
                 (phase == Phase::single && r.delivered == Owned::receiver)), "invalid owner release");
        held = prior();
        phase = phase == Phase::denied ? Phase::released : Phase::done;
    }
};
} // namespace compatible
