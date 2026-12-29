#include "Policy.h"

namespace osc::research::adaptive {
namespace {

bool same(evidence::Route a, evidence::Route b) {
    return a.build == b.build && a.binary == b.binary && a.config == b.config;
}

// Both bounds have already been checked against one live input. Require the
// same set of non-route items, including backing IDs, even when the sums match.
bool sameLedger(const OscMetricBounds& x, const OscMetricBounds& y) {
    if (x.verifiedZero != y.verifiedZero) return false;
    size_t a = 0, b = 0;
    for (size_t i = 0; i < y.count; ++i)
        b += y.charges[i].kind != OSC_METRIC_ROUTE;
    for (size_t i = 0; i < x.count; ++i) {
        const auto& c = x.charges[i];
        if (c.kind == OSC_METRIC_ROUTE) continue;
        ++a;
        bool found = false;
        for (size_t j = 0; j < y.count; ++j) {
            const auto& d = y.charges[j];
            if (c.id == d.id && c.bytes == d.bytes && c.kind == d.kind) found = true;
        }
        if (!found) return false;
    }
    return a == b;
}

Limits budget(OscMetricCall live, const Variant& v) {
    live.key.route = v.id;
    auto o = observeMemory(live, v.bounds);
    if (o.status != OSC_METRIC_CONFIRMED) return {o.status};
    const auto& e = o.estimate;
    // The project service planner rounds n + output. AC-02 allocated 1,024
    // additional rows in both arms. Count this on BOTH quotas, exactly once.
    if (e.kv.tail_bytes > v.allocatedKV) return {OSC_METRIC_DRIFT};
    const uint64_t extra = v.allocatedKV - e.kv.tail_bytes;
    if (extra > UINT64_MAX - e.required || extra > UINT64_MAX - e.kv.required_bytes)
        return {OSC_METRIC_INVALID};
    // This helper is only called for a zero-history RUN. Subtract the
    // protected allowances from the safe total. A process observation cannot
    // be covered by scratch for unrelated work or by the future chat reserve.
    const auto total = e.required + extra;
    const auto process = total - live.input.chat_reserve_bytes - o.memory.otherReserved;
    return {o.status, extra, e.kv.required_bytes + extra, total, process};
}

bool eligible(const evidence::Profile& p) {
    return p.researchOnly && !p.hostAttested && p.points == 2 && p.pairs == 4 &&
           p.wins == p.pairs && p.originalNs > p.currentNs && p.currentNs != 0 &&
           p.idsEqual && p.dictionaryCacheEqual && p.scoresEqual && p.samplesVerified &&
           p.originalSamples && p.currentSamples && p.zeroReuse && p.noSwapouts;
}

} // namespace

Decision advise(const Request& r) noexcept {
    const auto& h = r.env;
    const auto& q = r.live.input;
    if (!h.authorized || !h.serialized) return {};
    if (!h.fallbackChecked) return {Disposition::Denied, Cause::MissingFallback};
    if (!h.offlineReplay) return {Disposition::ExistingPolicy, Cause::Scope};
    if (!h.thermalOK || !h.pressureOK) return {Disposition::Defer, Cause::Pressure};
    if (q.work != OSC_KV_RUN || h.reused || q.shared_rows || q.candidate_rows ||
        q.held_prefix_bytes || q.held_private_bytes || q.in_flight_bytes || !h.loaded ||
        !h.greedyForced64 || q.page_bytes != 16384 || q.chat_reserve_bytes < 2560ULL*46080)
        return {Disposition::ExistingPolicy, Cause::Request};

    const evidence::Profile* match = nullptr;
    for (const auto& p : evidence::profiles) {
        if (p.n != q.prompt_tokens || p.outputLimit != q.output_limit || p.width != h.chunkWidth)
            continue;
        if (match) return {Disposition::Denied, Cause::Invalid};
        match = &p;
    }
    if (!match) return {Disposition::ExistingPolicy, Cause::Request};
    const auto& p = *match;
    if (p.host != h.host || p.power != h.power || p.ramBytes != h.ramBytes)
        return {Disposition::ExistingPolicy, Cause::UnknownDevice};
    if (h.checkpoint != p.checkpoint || h.tokenizer != p.tokenizer ||
        h.execution != p.execution || h.plan != p.plan)
        return {Disposition::ExistingPolicy, Cause::Model};
    if (h.prompt != p.dictionary.prompt && h.prompt != p.logbook.prompt)
        return {Disposition::ExistingPolicy, Cause::Request};
    if (!eligible(p)) return {Disposition::ExistingPolicy, Cause::NoEvidence};
    const auto& a = r.original;
    const auto& b = r.alternative;
    if (!a.id || a.id != r.live.key.route || !same(a.build,p.original) ||
        a.allocatedKV != p.allocatedKV)
        return {Disposition::Denied, Cause::Original};
    if (!b.id || b.id == a.id || !same(b.build,p.current) || b.allocatedKV != p.allocatedKV)
        return {Disposition::ExistingPolicy, Cause::Alternative};
    if (r.live.ceiling > h.ramBytes || !q.ceiling_bytes || !r.live.ceiling)
        return {Disposition::Denied, Cause::Invalid};

    const auto left = budget(r.live, a), right = budget(r.live, b);
    if (left.status != OSC_METRIC_CONFIRMED || right.status != OSC_METRIC_CONFIRMED)
        return {Disposition::Denied, Cause::Unconfirmed, left, right};
    if (a.reservedPrompt != h.prompt || b.reservedPrompt != h.prompt ||
        a.reservedConfig != a.build.config || b.reservedConfig != b.build.config ||
        !sameLedger(*a.bounds,*b.bounds))
        return {Disposition::Denied, Cause::Ledger, left, right};
    if (!r.live.accepted || left.kv > q.ceiling_bytes || right.kv > q.ceiling_bytes)
        return {Disposition::Defer, Cause::KvLimit, left, right};
    if (left.total > r.live.ceiling || right.total > r.live.ceiling)
        return {Disposition::Defer, Cause::TotalLimit, left, right};
    // A prior sample can veto a rehearsal. It never establishes an upper bound.
    if (p.originalPeakBytes > r.live.ceiling || p.peakBytes > r.live.ceiling)
        return {Disposition::Defer, Cause::SampleLimit, left, right};
    if (p.originalPeakBytes > left.process || p.peakBytes > right.process)
        return {Disposition::Denied, Cause::InsufficientBound, left, right};
    // admission-8192-02 verified both rounded mappings for the AC-02 checkpoint.
    // sameLedger has matched both arms' MODEL charges. Scratch cannot cover them.
    if (p.checkpoint != "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754" ||
        p.plan != "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440")
        return {Disposition::ExistingPolicy, Cause::NoEvidence, left, right};
    uint64_t remaining = 5354389504ULL + 2953527296ULL;
    for (size_t i = 0; i < a.bounds->count && remaining; ++i) {
        const auto& item = a.bounds->charges[i];
        if (item.kind == OSC_METRIC_MODEL)
            remaining = item.bytes >= remaining ? 0 : remaining - item.bytes;
    }
    if (remaining)
        return {Disposition::Denied, Cause::InsufficientBound, left, right};
    return {Disposition::Compare, Cause::PairedReplay, left, right, match};
}

Match audit(const Request& r, Arm arm, const Execution& x) noexcept {
    const auto decision = advise(r);
    if (decision.action != Disposition::Compare ||
        (arm != Arm::Original && arm != Arm::Alternative)) return {};
    const bool alt = arm == Arm::Alternative;
    const auto& v = alt ? r.alternative : r.original;
    const auto& p = *decision.evidence;
    const auto& receipt = r.env.prompt == p.dictionary.prompt ? p.dictionary : p.logbook;
    const auto& a = v.bounds->key;
    const auto& b = x.key;
    if (a.device != b.device || a.reader != b.reader || a.profile != b.profile ||
        a.lease != b.lease || a.generation != b.generation || a.ledger != b.ledger ||
        a.request != b.request || a.route != b.route || !same(x.build,v.build) ||
        x.prompt != receipt.prompt || x.predictions != receipt.predictions ||
        x.allocatedKV != v.allocatedKV || x.predicted != p.outputLimit || x.reused ||
        x.marker != (alt ? p.marker : Text{}) || x.admittedNs != r.live.nowNs ||
        x.startNs < x.admittedNs || x.startNs >= r.original.bounds->expiresNs ||
        x.startNs >= r.alternative.bounds->expiresNs || x.firstNs <= x.startNs)
        return {};
    return {true, x.firstNs - x.startNs};
}
} // namespace osc::research::adaptive
