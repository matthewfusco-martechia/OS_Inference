#include "AdmissionMetrics.h"

namespace osc::research {
namespace {
bool identity(const OscMetricKey& a, const OscMetricKey& b) {
    return a.device && a.reader && a.profile && a.lease && a.generation && a.ledger && a.request && a.route &&
           a.device == b.device && a.reader == b.reader && a.profile == b.profile && a.lease == b.lease &&
           a.generation == b.generation && a.ledger == b.ledger && a.request == b.request && a.route == b.route;
}

bool same(const OscProjectBudgetInput& a, const OscProjectBudgetInput& b) {
    return a.ceiling_bytes == b.ceiling_bytes && a.chat_reserve_bytes == b.chat_reserve_bytes &&
           a.held_prefix_bytes == b.held_prefix_bytes && a.held_private_bytes == b.held_private_bytes &&
           a.in_flight_bytes == b.in_flight_bytes && a.page_bytes == b.page_bytes &&
           a.prompt_tokens == b.prompt_tokens && a.output_limit == b.output_limit &&
           a.shared_rows == b.shared_rows && a.candidate_rows == b.candidate_rows && a.work == b.work;
}

bool same(const OscProjectBudget& a, const OscProjectBudget& b) {
    return a.held_bytes == b.held_bytes && a.candidate_bytes == b.candidate_bytes &&
           a.chunk_bytes == b.chunk_bytes && a.tail_bytes == b.tail_bytes &&
           a.extra_bytes == b.extra_bytes && a.peak_bytes == b.peak_bytes &&
           a.required_bytes == b.required_bytes;
}

bool add(uint64_t& value, uint64_t bytes) {
    if (bytes > UINT64_MAX - value) return false;
    value += bytes;
    return true;
}
}  // namespace

Observation observeMemory(const OscMetricCall& live, const OscMetricBounds* bounds) noexcept {
    if (!bounds) return {};
    const auto& b = *bounds;
    const auto& q = live.input;
    if (!identity(live.key, b.key) || !same(q, b.input) || live.ceiling != b.ceiling)
        return {OSC_METRIC_MISMATCH};
    if (!b.issuedNs || b.issuedNs > live.nowNs || live.nowNs >= b.expiresNs)
        return {OSC_METRIC_STALE};
    if (!b.charges || !b.count || b.count > OSC_METRIC_MAX_CHARGES || live.accepted > 1)
        return {OSC_METRIC_INVALID};

    uint32_t seen = 0;
    uint64_t model = 0, fixed = 0, other = 0, paused = 0, foreground = 0, route = 0;
    uint64_t prefix = 0, held = 0, flight = 0;
    for (size_t i = 0; i < b.count; ++i) {
        const auto& c = b.charges[i];
        if (!c.id || !c.bytes) return {OSC_METRIC_INVALID};
        for (size_t j = 0; j < i; ++j)
            if (c.id == b.charges[j].id) return {OSC_METRIC_OVERLAP};
        uint64_t* value;
        switch (c.kind) {
            case OSC_METRIC_MODEL: value = &model; break;
            case OSC_METRIC_FIXED: value = &fixed; break;
            case OSC_METRIC_OTHER: value = &other; break;
            case OSC_METRIC_PAUSED: value = &paused; break;
            case OSC_METRIC_FOREGROUND: value = &foreground; break;
            case OSC_METRIC_ROUTE: value = &route; break;
            case OSC_METRIC_PREFIX: value = &prefix; break;
            case OSC_METRIC_PRIVATE: value = &held; break;
            case OSC_METRIC_FLIGHT: value = &flight; break;
            default: return {OSC_METRIC_INVALID};
        }
        if (!add(*value, c.bytes)) return {OSC_METRIC_INVALID};
        seen |= c.kind;
    }
    if ((b.verifiedZero & seen) || (b.verifiedZero | seen) != OSC_METRIC_ALL ||
        !model || !fixed || !route || bool(paused) != bool(flight) ||
        bool(foreground) != (q.work != OSC_KV_CHAT && q.chat_reserve_bytes != 0))
        return {OSC_METRIC_INCOMPLETE};
    // These three charges are already included by osc_project_budget.
    if (prefix != q.held_prefix_bytes || held != q.held_private_bytes || flight != q.in_flight_bytes)
        return {OSC_METRIC_DRIFT};
    if (!add(model, fixed) || !add(other, paused) || !add(other, foreground))
        return {OSC_METRIC_INVALID};
    Memory memory{live.ceiling, model, other};
    const auto e = estimate(q, memory, route);
    if (e.admission == Admission::Invalid) return {OSC_METRIC_INVALID};
    if (!same(e.kv, live.observed) || (e.kv.required_bytes <= q.ceiling_bytes) != bool(live.accepted))
        return {OSC_METRIC_DRIFT};
    return {OSC_METRIC_CONFIRMED, memory, route, e};
}
}  // namespace osc::research

extern "C" OscMetricResult osc_observe_memory(const OscMetricCall* live, const OscMetricBounds* bounds) {
    if (!live) return {};
    const auto r = osc::research::observeMemory(*live, bounds);
    return {r.status, r.estimate.admission == osc::research::Admission::Run,
            r.memory.ceiling, r.memory.residentNonKV, r.memory.otherReserved, r.addedScratch,
            r.estimate.required, r.estimate.kv};
}
