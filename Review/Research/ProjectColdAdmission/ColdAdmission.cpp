#include "ColdAdmission.h"
#include "ColdSlots.h"
#include <algorithm>
#include <limits>

namespace osc::research::cold {
namespace {

constexpr bool uniqueTickets() {
    for (const auto& a : slots) {
        unsigned count = 0;
        for (const auto& b : slots) count += (a.slot == b.slot || a.ticket == b.ticket);
        if (count != 1 || a.profile >= evidence::profiles.size()) return false;
    }
    return slots.size() == 16;
}
static_assert(uniqueTickets());

bool add(Bytes& total, Bytes amount) noexcept {
    if (amount > std::numeric_limits<Bytes>::max() - total) return false;
    total += amount;
    return true;
}
bool same(const Binding& a, const Binding& b) noexcept {
    return a.ticket == b.ticket && a.device == b.device && a.owner == b.owner &&
           a.request == b.request && a.generation == b.generation && a.ledger == b.ledger &&
           a.lease == b.lease && a.kvLimit == b.kvLimit && a.hostLimit == b.hostLimit &&
           a.processExclusive == b.processExclusive;
}
bool match(const Request& r, const Slot& s, const evidence::Profile& p) noexcept {
    const auto route = s.current ? p.current : p.original;
    const auto doc = s.logbook ? p.logbook : p.dictionary;
    return r.binding.ticket == s.ticket && r.route.build == route.build &&
           r.route.binary == route.binary && r.route.config == route.config &&
           r.host == p.host && r.power == p.power && r.ram == p.ramBytes &&
           r.checkpoint == p.checkpoint && r.tokenizer == p.tokenizer &&
           r.execution == p.execution && r.plan == p.plan && r.prompt == doc.prompt &&
           p.researchOnly && !p.hostAttested && p.samplesVerified && p.zeroReuse &&
           p.noSwapouts && p.idsEqual && p.scoresEqual && p.dictionaryCacheEqual &&
           p.pairs == 4 && s.peak && s.rss;
}
} // namespace

Review inspect(const Request& r, const Scenario* scenario) noexcept {
    const auto& b = r.binding;
    if (!r.authorized || !r.serial || !r.cold || !r.forced64 || !r.unspent ||
        !b.device || !b.owner || !b.request || !b.generation || !b.ledger || !b.lease ||
        !r.nowNs) return {Finding::Invalid,Reason::Attempt};
    const Slot* hit = nullptr;
    for (const auto& s : slots) if (s.slot == r.slot) hit = &s;
    if (!hit) return {};
    const auto& p = evidence::profiles[hit->profile];
    if (!match(r,*hit,p)) return {Finding::Invalid,Reason::Scope};
    // Cold CLI only. Do not adapt reuse, prior work, project service or a
    // timed-state diagnostic to a timed CLI slot.
    const auto& q = r.kv;
    if (!b.kvLimit || b.kvLimit > maxKV || !b.processExclusive ||
        b.processExclusive > processStop || !b.hostLimit || b.hostLimit > r.ram ||
        r.reused || r.group != 64 || r.bits != 4 || r.width != p.width ||
        r.allocated != p.allocatedKV || q.work != OSC_KV_RUN || q.page_bytes != 16384 ||
        q.prompt_tokens != p.n || q.output_limit != p.outputLimit || q.output_limit != 64 ||
        q.chat_reserve_bytes != chat || q.ceiling_bytes != b.kvLimit ||
        q.shared_rows || q.candidate_rows || q.held_prefix_bytes || q.held_private_bytes ||
        q.in_flight_bytes) return {Finding::Invalid,Reason::Geometry};

    OscProjectBudget kv{};
    const bool baseFits = osc_project_budget(&q, &kv);
    if (!kv.required_bytes || kv.tail_bytes + 1024 * row != r.allocated ||
        kv.required_bytes != kv.tail_bytes + chat) return {Finding::Invalid,Reason::Geometry};
    Review v{};
    v.active = (Bytes(p.n) + 63) * row;
    v.plannerTail = kv.tail_bytes;
    v.allocated = r.allocated;
    v.kvRequired = v.allocated + chat;
    // The route-level worst sample matters even for the smaller of two
    // observations on this exact slot. A sample already includes resident KV.
    v.observation = std::max({hit->peak, hit->rss,
                              hit->current ? p.peakBytes : p.originalPeakBytes});
    v.processFloor = std::max(v.allocated,v.observation);
    v.hostFloor = v.processFloor;
    if (!add(v.hostFloor,chat)) return {Finding::Invalid,Reason::Overflow};
    auto finish = [&](Finding f, Reason c) { v.finding = f; v.reason = c; return v; };
    if (scenario) {
        const auto& s = *scenario;
        if (!same(s.binding,b)) return {Finding::Invalid,Reason::Scope};
        if (!s.issuedNs || s.issuedNs > r.nowNs || s.expiresNs <= r.nowNs)
            return {Finding::Invalid,Reason::Stale};
        if (s.origin == Origin::Scenario) {
            // Preserve known host commitments even if the process bound is
            // incomplete. A partially specified charge is not a valid ID.
            for (unsigned i=0; i<Classes; ++i) {
                const auto& cost = s.costs[i];
                if (!cost.backing && !cost.bytes) continue;
                if (!cost.backing || !cost.bytes) return {Finding::Invalid,Reason::Scope};
                for (unsigned j=0; j<i; ++j)
                    if (cost.backing == s.costs[j].backing) return {Finding::Invalid,Reason::Overlap};
            }
            v.hostOther = s.costs[OtherHost].bytes;
            v.chatScratch = s.costs[ChatScratch].bytes;
            if (!add(v.hostFloor,v.hostOther) || !add(v.hostFloor,v.chatScratch))
                return {Finding::Invalid,Reason::Overflow};
        }
    }
    if (!r.pressureOK) return finish(Finding::TooSmall,Reason::Pressure);
    if (!baseFits || v.kvRequired > b.kvLimit)
        return finish(Finding::TooSmall,Reason::KVLimit);
    if (v.processFloor >= b.processExclusive)
        return finish(Finding::TooSmall,Reason::ProcessLimit);
    if (v.hostFloor > b.hostLimit)
        return finish(Finding::TooSmall,Reason::HostLimit);
    if (!scenario || scenario->origin != Origin::Scenario)
        return finish(Finding::NotBounded,Reason::NoProof);

    const auto& cost = scenario->costs;
    for (const auto& item : cost)
        if (!item.bytes) return finish(Finding::NotBounded,Reason::NoProof);
    if (cost[PrivateKV].bytes != v.allocated || cost[ChatKV].bytes != chat ||
        cost[ShardA].bytes % q.page_bytes || cost[ShardB].bytes % q.page_bytes)
        return {Finding::Invalid,Reason::Geometry};
    v.model = cost[ShardA].bytes;
    if (!add(v.model,cost[ShardB].bytes)) return {Finding::Invalid,Reason::Overflow};
    v.fixed = cost[Fixed].bytes;
    v.load = cost[LoadTemporary].bytes;
    v.initialization = cost[Initialization].bytes;
    v.scratch = cost[RouteScratch].bytes;
    // Assume overlap until an independently validated release boundary exists.
    // Non-KV memory for the prospective chat belongs to the whole host only.
    Memory memory{b.hostLimit,v.model,v.hostOther};
    Bytes scratch = v.load;
    if (!add(memory.residentNonKV,v.fixed) || !add(memory.otherReserved,v.chatScratch) ||
        !add(scratch,v.initialization) || !add(scratch,v.scratch))
        return {Finding::Invalid,Reason::Overflow};
    const auto result = estimate(q,memory,scratch);
    if (result.admission == Admission::Invalid || result.kv.required_bytes != kv.required_bytes)
        return {Finding::Invalid,Reason::Overflow};
    v.hostScenario = result.required;
    if (!add(v.hostScenario,v.allocated-v.plannerTail)) return {Finding::Invalid,Reason::Overflow};
    v.processScenario = v.hostScenario - memory.otherReserved - chat;
    if (v.processScenario < v.processFloor)
        return finish(Finding::Invalid,Reason::BoundBelowObservation);
    if (v.processScenario >= b.processExclusive)
        return finish(Finding::TooSmall,Reason::ProcessLimit);
    if (v.hostScenario > b.hostLimit)
        return finish(Finding::TooSmall,Reason::HostLimit);
    return finish(Finding::ScenarioOnly,Reason::Counterfactual);
}
} // namespace osc::research::cold
