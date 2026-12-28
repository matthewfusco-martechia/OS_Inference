#include "ProjectQueue.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace project_trial {
Queue::Queue(const std::vector<Scope>& grants, Ceiling limit, uint32_t pageBytes)
    : ceiling(static_cast<uint64_t>(limit)), page(pageBytes) {
    if ((limit != Ceiling::normal && limit != Ceiling::provisioned) ||
        (page != 4096 && page != 8192 && page != 16384))
        throw std::invalid_argument("Unsupported budget or mapping page");
    for (const auto& grant : grants) {
        if (std::find(grant.begin(), grant.end(), 0) != grant.end() ||
            !domains.try_emplace(grant).second)
            throw std::invalid_argument("Missing or duplicate scope");
    }
}

bool Queue::enabled(const Scope& scope) const {
    auto it = domains.find(scope);
    return it != domains.end() && it->second.enabled;
}

Id Queue::agent(const Scope& scope, unsigned slot, uint32_t tokens,
                const std::vector<uint32_t>& ids) {
    // Frozen ProjectPlan geometries, preserving one final prompt ID for logits.
    if (!enabled(scope) || slot >= 8 || (tokens != 8192 && tokens != 32704) ||
        agents.size() + bool(background) >= 8 || ticket == UINT64_MAX) return 0;
    const uint32_t width = tokens == 8192 ? 2048 : 2044;
    if (ids.size() >= tokens || ids.size() % width ||
        std::any_of(ids.begin(), ids.end(), [](uint32_t id) { return id >= 151936; })) return 0;
    auto same = [&](const Request& r) { return r.scope == scope && r.slot == slot; };
    if ((background && same(background->request)) ||
        std::any_of(agents.begin(), agents.end(), same)) return 0;
    agents.push_back({scope, ++ticket, tokens, 64, width, slot, ids});
    return ticket;
}

Id Queue::chat(const Scope& scope, uint32_t tokens, uint32_t output) {
    if (!enabled(scope) || !tokens || tokens > 2048 || !output || output > 256 ||
        chats.size() + bool(foreground) >= 16 || ticket == UINT64_MAX) return 0;
    chats.push_back({scope, ++ticket, tokens, output, 0, 0, {}});
    return ticket;
}

Accounting Queue::bytes() const {
    Accounting a;
    for (const auto& item : domains) {
        a.prefix += item.second.bytes;
        for (const auto& slot : item.second.branches) a.tails += slot.bytes;
    }
    if (background) a.background = background->budget.extra_bytes;
    if (foreground) a.chat = foreground->budget.extra_bytes;
    return a;
}

bool Queue::plan(const Request& r, OscProjectBudget& budget, uint32_t& reused) const {
    const auto& d = domains.at(r.scope);
    const auto held = bytes();
    reused = 0;
    if (r.width && d.width == r.width) {
        const auto n = std::min(d.ids.size(), r.ids.size());
        const auto end = std::mismatch(d.ids.begin(), d.ids.begin() + n, r.ids.begin()).first;
        reused = uint32_t(end - d.ids.begin()) / r.width * r.width;
    }
    OscProjectBudgetInput in{};
    in.ceiling_bytes = ceiling;
    in.chat_reserve_bytes = reserve;
    in.held_prefix_bytes = held.prefix;
    in.held_private_bytes = held.tails;
    in.in_flight_bytes = held.background + held.chat;
    in.page_bytes = page;
    in.prompt_tokens = r.tokens;
    in.output_limit = r.output;
    in.shared_rows = reused;
    in.work = r.width ? OSC_KV_RUN : OSC_KV_CHAT;
    if (!r.ids.empty() && !d.bytes) {
        in.work = OSC_KV_CREATE;
        in.shared_rows = in.candidate_rows = uint32_t(r.ids.size());
    }
    const bool fits = osc_project_budget(&in, &budget);
    if (!fits && !budget.required_bytes) throw std::logic_error("Invalid planner input");
    return fits;
}

std::optional<Wait> Queue::blocked() const {
    if (running || background || agents.empty()) return {};
    OscProjectBudget b{};
    uint32_t reused;
    const auto& r = agents.front();
    if (plan(r, b, reused)) return {};
    return Wait{r.id, b.required_bytes, r.bypassed};
}

void Queue::admit() {
    if (background) return;
    for (auto it = agents.begin(); it != agents.end(); ++it) {
        OscProjectBudget b{};
        uint32_t reused;
        if (plan(*it, b, reused)) {
            if (it != agents.begin()) agents.front().bypassed = true;
            background.emplace(Reservation{std::move(*it), b, reused, reused});
            agents.erase(it);
            return;
        }
        // A blocked head permits one smaller turn, then waits for an
        // explicit release or cancellation. Never silently evict history.
        if (agents.front().bypassed) return;
    }
}

std::optional<Step> Queue::next() {
    if (running) return {};
    if (serial == UINT64_MAX) throw std::overflow_error("Step identity exhausted");
    if (lastChat) admit();
    if (!lastChat || !background) {
        // A paused reader can serve only its own scope. At a turn boundary
        // take the global oldest ticket, even if another project is queued.
        auto it = std::find_if(chats.begin(), chats.end(), [&](const Request& r) {
            return !background || background->request.scope == r.scope;
        });
        // A foreign head can be passed once. Even a stream of cancelled
        // background turns cannot restart that credit at every pause.
        if (it != chats.end() && (it == chats.begin() || !chats.front().bypassed)) {
            OscProjectBudget b{};
            uint32_t reused;
            if (!plan(*it, b, reused)) throw std::logic_error("Protected chat capacity lost");
            if (it != chats.begin()) chats.front().bypassed = true;
            foreground.emplace(Reservation{std::move(*it), b, 0, 0});
            chats.erase(it);
            const auto& r = foreground->request;
            lastChat = true;
            running = Step{r.scope, r.id, ++serial, Kind::chat, 0, r.output, 0};
            return running;
        }
    }
    if (!lastChat) admit();
    if (!background) return {};
    const auto& b = *background;
    const auto& r = b.request;
    lastChat = false;
    const bool prefill = b.completed < r.tokens - 1;
    const auto end = prefill ? std::min(b.completed + r.width, r.tokens - 1) : r.output;
    running = Step{r.scope, r.id, ++serial, prefill ? Kind::prefill : Kind::decode,
                   prefill ? b.completed : 0, end, b.reused};
    return running;
}

Result Queue::drain(const Scope& scope, Id sequence, bool success) {
    if (!running || running->scope != scope || running->serial != sequence) return Result::invalid;
    const auto step = *running;
    running.reset();
    auto& d = domains.at(scope);
    if (!d.enabled) {
        background.reset();
        foreground.reset();
        domains.erase(scope);
        return Result::discarded;
    }
    if (foreground) {
        const bool delivered = success && !foreground->cancelled;
        foreground.reset(); // ephemeral ticket, no retained chat allocation
        if (background && (!success || background->cancelled)) background.reset();
        return delivered ? Result::delivered : Result::discarded;
    }
    auto& b = *background;
    if (!success || b.cancelled) {
        background.reset();
        return Result::discarded;
    }
    if (step.kind == Kind::prefill) {
        b.completed = step.end;
        return Result::advanced;
    }
    if (b.budget.candidate_bytes) {
        d.ids = std::move(b.request.ids);
        d.bytes = b.budget.candidate_bytes;
        d.width = b.request.width;
    }
    d.branches[b.request.slot] = {b.request.id, b.budget.tail_bytes};
    background.reset();
    return Result::committed;
}

bool Queue::cancel(const Scope& scope, Id id) {
    if (!enabled(scope)) return false;
    auto match = [&](const Request& r) { return r.id == id && r.scope == scope; };
    for (auto* line : {&agents, &chats}) {
        auto it = std::find_if(line->begin(), line->end(), match);
        if (it != line->end()) {
            line->erase(it);
            return true;
        }
    }
    for (auto* turn : {&foreground, &background}) {
        if (*turn && match((*turn)->request) && !(*turn)->cancelled) {
            if (running) (*turn)->cancelled = true;
            else turn->reset();
            return true;
        }
    }
    return false;
}

bool Queue::release(const Scope& scope, Id id) {
    if (!id || !enabled(scope)) return false;
    auto& slots = domains.at(scope).branches;
    for (unsigned i = 0; i < slots.size(); ++i) {
        if (slots[i].ticket != id) continue;
        if (background && background->request.scope == scope && background->request.slot == i)
            return false;
        slots[i] = {};
        return true;
    }
    return false;
}

bool Queue::revoke(const Scope& scope) {
    if (!enabled(scope)) return false;
    domains.at(scope).enabled = false;
    for (auto* line : {&agents, &chats}) {
        line->erase(std::remove_if(line->begin(), line->end(),
            [&](const Request& r) { return r.scope == scope; }), line->end());
    }
    if (running && running->scope == scope) return true; // charged until drained
    if (background && background->request.scope == scope) background.reset();
    domains.erase(scope);
    return true;
}
} // namespace project_trial
