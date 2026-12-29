#include "Transition.h"
#include "ColdSlots.h"
#include <limits>

namespace osc::research::transition {
namespace {
constexpr Bytes bit(unsigned layer) { return Bytes(1) << layer; }
constexpr Bytes all = bit(layers) - 1;
constexpr Bytes perLayer = cold::row / layers;
static_assert(perLayer * layers == cold::row);
unsigned count(Bytes mask) {
    unsigned n = 0;
    for (; mask; mask &= mask - 1) ++n;
    return n;
}
}

Trial::Trial(const cold::Request& r, const cold::Scenario& s, Limits smaller) noexcept {
    // No relaxing the stock outer comparison to make the trial possible.
    // Neither observations nor absent costs can enter the simulation.
    const auto base = cold::inspect(r, &s);
    if (base.finding != cold::Finding::ScenarioOnly) {
        if (base.finding == cold::Finding::NotBounded) setup_ = Finding::Unknown;
        if (base.finding == cold::Finding::TooSmall) setup_ = Finding::Defer;
        return;
    }
    const auto& b = r.binding;
    if (!smaller.kv || !smaller.processExclusive || !smaller.host ||
        smaller.kv > b.kvLimit || smaller.processExclusive > b.processExclusive ||
        smaller.host > b.hostLimit || b.request == std::numeric_limits<Bytes>::max() ||
        b.ledger == std::numeric_limits<Bytes>::max()) return;
    for (const auto& h : cold::slots) {
        if (h.slot != r.slot || !h.current) continue;
        owner_ = b;
        owner_.ticket = h.ticket;  // immutable static storage; never borrow a caller string
        limits_ = smaller;
        n_ = r.kv.prompt_tokens;
        clock_ = r.nowNs;
        expiry_ = s.expiresNs;
        // Subtotals were overflow-checked by the enclosing ColdAdmission comparison.
        memory_ = {smaller.host, base.model + base.fixed, base.hostOther + base.chatScratch};
        scratch_ = base.load + base.initialization + base.scratch;
        floor_ = base.observation;
        setup_ = Finding::Illustration;
    }
}

bool Trial::valid(const Snapshot& now, bool cleanup) noexcept {
    const auto& b = now.binding;
    const bool ok = setup_ == Finding::Illustration && now.authorized && now.serial &&
        (cleanup || now.pressureOK) && now.now >= clock_ && now.now < expiry_ &&
        b.ticket == owner_.ticket && b.device == owner_.device && b.owner == owner_.owner &&
        b.lease == owner_.lease && b.generation == owner_.generation &&
        b.request == owner_.request + continuation_ && b.ledger == owner_.ledger + continuation_ &&
        b.kvLimit == owner_.kvLimit && b.hostLimit == owner_.hostLimit &&
        b.processExclusive == owner_.processExclusive;
    if (now.now > clock_) clock_ = now.now;
    if (!ok) cancel();
    return ok;
}

bool Trial::options(const Snapshot& s, Path path) const noexcept {
    if (!continuation_) return !s.surrendered && !s.prefixVerified &&
        (path == Path::Tight || path == Path::Stock);
    if (path == Path::Replace) return !s.prefixVerified && !s.surrendered;
    if (!s.prefixVerified || s.surrendered != (path == Path::SurrenderGrowth)) return false;
    if (n_ + 512 + 64 <= pitch_) return path == Path::InPlace;
    return path == Path::AtomicGrowth || path == Path::SurrenderGrowth;
}

Comparison Trial::compare(const Snapshot& s, Path path) noexcept {
    quoted_ = false;
    if (setup_ != Finding::Illustration) return {setup_};
    if ((phase_ != Phase::Empty && phase_ != Phase::Ready) ||
        !valid(s) || !options(s, path)) return {};
    OscProjectBudgetInput q{};
    q.work = OSC_KV_RUN;
    q.page_bytes = 16384;
    q.ceiling_bytes = limits_.kv;
    q.chat_reserve_bytes = cold::chat;
    q.prompt_tokens = n_ + (continuation_ ? 512 : 0);
    q.output_limit = 64;
    OscProjectBudget nominal{};
    (void)osc_project_budget(&q, &nominal);
    if (!nominal.required_bytes || nominal.tail_bytes % cold::row) return {};
    const unsigned tight = unsigned(nominal.tail_bytes / cold::row);
    const unsigned capacity = path == Path::InPlace ? pitch_ :
                              path == Path::Tight ? tight : tight + 1024;
    if (capacity < tight || capacity > 131072) return {};
    // RUN already charges the entire minimum tail. Add only its padding.
    // Reuse aliases the original. Surrender's last step has the largest sum:
    // (40-i)*old/40 + (i+1)*new/40, i=0..39. A new step is forbidden until
    // every preceding release is acknowledged. Atomic old storage stays live.
    q.held_private_bytes = path == Path::InPlace ? 0 :
        path == Path::SurrenderGrowth ? pitch_ * perLayer : owned();
    q.in_flight_bytes = (capacity-tight) * cold::row;
    const auto e = estimate(q, memory_, scratch_);
    if (e.admission == Admission::Invalid || e.kv.tail_bytes != nominal.tail_bytes) return {};
    const auto process = e.required - memory_.otherReserved - cold::chat;
    const auto finding = process < floor_ ? Finding::Unknown :
        e.admission == Admission::Defer || process >= limits_.processExclusive ?
        Finding::Defer : Finding::Illustration;
    choice_ = {finding, capacity, e.kv.required_bytes, process, e.required,
               capacity * cold::row, q.held_private_bytes};
    path_ = path;
    quoted_ = finding == Finding::Illustration;
    return choice_;
}

Finding Trial::begin(const Snapshot& s, Path actual, unsigned pitch) noexcept {
    // A path switch after staging starts is a failed attempt. Keep all
    // already-owned layers charged, and never fall through to another path.
    if (phase_ == Phase::Staging) { cancel(); return Finding::Invalid; }
    if (!quoted_ || !valid(s)) return Finding::Invalid;
    quoted_ = false;
    if (path_ != actual || pitch != choice_.pitch || !options(s, actual))
        return Finding::Requote;
    phase_ = Phase::Staging;
    next_ = 0;
    return Finding::Illustration;
}

bool Trial::stage(const Snapshot& s, unsigned layer) noexcept {
    if (phase_ != Phase::Staging || !valid(s) || path_ == Path::InPlace ||
        layer >= layers || layer != next_) return false;
    if (!options(s, path_)) { cancel(); return false; }
    if (path_ == Path::SurrenderGrowth && layer && (first_ & bit(layer-1))) return false;
    auto& mask = continuation_ ? second_ : first_;
    if (!continuation_) pitch_ = choice_.pitch;
    mask |= bit(layer);
    ++next_;
    return true;
}

bool Trial::release(const Snapshot& s, Release r) noexcept {
    if (!valid(s, true) || r.layer >= layers || r.planeMask != 63 ||
        !r.drained || !r.noAliases || !r.relinquished) return false;
    const auto& b = r.allocation;
    const bool old = b.request == owner_.request;
    if ((!old && b.request != owner_.request + 1) || b.ledger != owner_.ledger + !old ||
        b.ticket != owner_.ticket || b.device != owner_.device || b.owner != owner_.owner ||
        b.lease != owner_.lease || b.generation != owner_.generation ||
        b.hostLimit != owner_.hostLimit || b.kvLimit != owner_.kvLimit ||
        b.processExclusive != owner_.processExclusive) return false;
    auto& mask = old ? first_ : second_;
    if (!(mask & bit(r.layer))) return false;
    if (phase_ == Phase::Staging) {
        if (!options(s, path_)) { cancel(); return false; }
        if (path_ != Path::SurrenderGrowth || !old ||
            next_ != r.layer+1 || !(second_ & bit(r.layer)) ||
            r.verifiedCopyRows != n_ + 63) return false;
        lost_ = true;
    } else if (phase_ == Phase::Published) {
        if (!old || path_ == Path::InPlace) return false;
    } else if (phase_ == Phase::Cancelled) {
        if (old && continuation_ && !lost_) return false;
    } else if (phase_ != Phase::Retiring) return false;
    mask &= ~bit(r.layer);
    return true;
}

bool Trial::publish(const Snapshot& s) noexcept {
    if (phase_ != Phase::Staging || !valid(s)) return false;
    if (!options(s, path_)) { cancel(); return false; }
    if (path_ != Path::InPlace && next_ != layers) return false;
    if (path_ == Path::SurrenderGrowth && first_) return false;
    phase_ = continuation_ ? Phase::Published : Phase::Ready;
    continuation_ = true;
    return true;
}

void Trial::cancel() noexcept {
    quoted_ = false;
    if (phase_ != Phase::Published && phase_ != Phase::Retiring) phase_ = Phase::Cancelled;
}

bool Trial::retire(const Snapshot& s) noexcept {
    if (!valid(s, true) || phase_ == Phase::Staging || phase_ == Phase::Retiring) return false;
    quoted_ = false;
    phase_ = Phase::Retiring;
    return true;
}

Bytes Trial::owned() const noexcept {
    return (count(first_)*Bytes(pitch_) + count(second_)*Bytes(choice_.pitch))*perLayer;
}
Bytes Trial::chargedKV() const noexcept {
    if (setup_ != Finding::Illustration) return 0;
    if (phase_ == Phase::Staging) return choice_.kv;
    return owned() + cold::chat;
}
bool Trial::priorIntact() const noexcept {
    return continuation_ && first_ == all && !lost_ &&
           phase_ != Phase::Published && phase_ != Phase::Retiring;
}
bool Trial::finished() const noexcept { return phase_ == Phase::Retiring && !owned(); }

} // namespace osc::research::transition
