#pragma once
#include "Policy.h"
#include "Cards.h"

// In-process, read-only extra veto. No successful action can start a reader.
// Pass the live request BEFORE consume, preparation, KV mutation or output.
namespace osc::research::ready {
using U = std::uint64_t;
using Text = std::string_view;
namespace a = osc::research::adaptive;
inline constexpr U page = 16384, cap = 12ULL<<30, kvCap = 2560ULL<<20;
inline constexpr U chat = 2560ULL*46080, maxAge = 500000000;
inline constexpr std::array<U,2> mapped = {5354389504ULL,2953527296ULL};
inline constexpr U mapBytes = mapped[0]+mapped[1];

// Supplied independently by the serialized owner. No CLI or model fields
// confer authority. All clocks use the same monotonic domain as live.nowNs.
struct Window {
    OscMetricKey original{};
    U alternative = 0;
    std::uint32_t slot = 0;
    a::Arm arm = a::Arm::Original;
    Text ticket{}, prompt{}, selectedBinary{};
    // Layers, Q heads, KV heads, channels, bits, K/V group, pitch, chunks.
    std::array<std::uint32_t,9> geometry{};
    std::array<U,2> shardMappings{};
    bool held = false, descriptors = false, untouched = false;
    bool boundsVerified = false, attested = false;
    U begin = 0, end = 0, baselineSwap = 0, swaps = 0, pressure = 0;
    U freePages = 0, secured = 0, headroom = 0, readyBytes = 0;
    // Optional ID of a fully secured, already backed, non-evictable MODEL
    // charge. Never infer this from the mmap lengths or the process sample.
    U modelBacking = 0;
    Text stamp{}, summary{};
    U reviewEpoch = 0, currentEpoch = 0, reviewed = 0, reviewExpires = 0;
};

enum class Action { Reject, Defer, ReviewExisting };
enum class Reason { Invalid, Prior, Telemetry, StockFit, AlternativeFit, Calibration, QualityState, ResearchOnly };
struct Result {
    Action action = Action::Reject;
    Reason reason = Reason::Invalid;
    U originalDemand = 0, alternativeDemand = 0;
};

inline bool sameKey(const OscMetricKey& x,const OscMetricKey& y) noexcept {
    return x.device==y.device && x.reader==y.reader && x.profile==y.profile &&
           x.lease==y.lease && x.generation==y.generation && x.ledger==y.ledger &&
           x.request==y.request && x.route==y.route;
}

[[nodiscard]] inline Result review(const a::Request& r,const Window& w) noexcept {
    // Recompute on this snapshot. An old Compare value is never an input.
    const auto d = a::advise(r);
    if (d.action!=a::Disposition::Compare)
        return {d.action==a::Disposition::Defer ? Action::Defer : Action::Reject,Reason::Prior};
    if (!d.evidence || !r.original.bounds || !r.alternative.bounds ||
        !w.held || !w.untouched || !w.descriptors || !w.boundsVerified || !w.attested) return {};
    const auto& p=*d.evidence;
    const auto& l=r.live;
    const auto now=l.nowNs;
    const Card* c=nullptr;
    for (const auto& item : cards) if (item.slot==w.slot) c=&item;
    if (!c || p.plan!=plan || c->ticket!=w.ticket || c->n!=p.n ||
        w.arm!=(c->alt ? a::Arm::Alternative : a::Arm::Original) ||
        w.prompt!=r.env.prompt || w.prompt!=(c->dictionary ? p.dictionary.prompt : p.logbook.prompt) ||
        w.selectedBinary!=(c->alt ? p.current.binary : p.original.binary) ||
        !sameKey(w.original,l.key) || w.alternative!=r.alternative.id ||
        w.geometry!=std::array<std::uint32_t,9>{40,40,8,128,4,64,64,c->pitch,c->n/p.width} ||
        w.shardMappings!=mapped || p.allocatedKV!=U(c->pitch)*46080 ||
        l.input.ceiling_bytes>kvCap || l.input.chat_reserve_bytes!=chat || l.ceiling>=cap)
        return {};
    if (!w.begin || w.begin>w.end || w.end>now || r.original.bounds->issuedNs>w.begin ||
        r.alternative.bounds->issuedNs>w.begin || w.swaps<w.baselineSwap ||
        w.pressure>100 || w.freePages>p.ramBytes/page || !w.secured || w.secured>p.ramBytes ||
        !w.headroom || w.headroom>p.ramBytes || !w.readyBytes || w.readyBytes>p.ramBytes)
        return {};

    // advise validated both leases and class totals (including overflow),
    // actual CLI pitch, exact same non-route charges and all ceiling checks.
    const auto& b=*r.original.bounds;
    U resident=0;
    bool covered=w.modelBacking==0;
    for (size_t i=0;i<b.count;++i) {
        const auto& x=b.charges[i];
        if (x.kind==OSC_METRIC_MODEL || x.kind==OSC_METRIC_FIXED) {
            if (x.bytes>cap-resident) return {};
            resident+=x.bytes;
        }
        if (x.kind==OSC_METRIC_MODEL && x.id==w.modelBacking && x.bytes==mapBytes)
            covered=true;
    }
    if (!covered || w.readyBytes>resident) return {};
    const U credit=w.modelBacking ? mapBytes : 0;
    // Each sum fits: total <= ceiling < 12 GiB, headroom <= attested 48 GiB.
    // Credit changes only the unbacked demand, never a host or process limit.
    const U stock=d.original.total+w.headroom, alt=d.alternative.total+w.headroom;
    const U left=stock-credit, right=alt-credit;
    if (now-w.begin>maxAge || w.pressure<32 || w.swaps!=w.baselineSwap)
        return {Action::Defer,Reason::Telemetry,left,right};
    const auto fits=[&](U total,U demand) {
        return total<=l.ceiling && demand<=w.secured && demand<=w.freePages*page;
    };
    if (!fits(stock,left)) return {Action::Defer,Reason::StockFit,left,right};
    if (!fits(alt,right)) return {Action::ReviewExisting,Reason::AlternativeFit,left,right};
    if (w.stamp!=stamp || w.summary!=summary || !w.reviewEpoch || w.reviewEpoch!=w.currentEpoch ||
        !w.reviewed || w.reviewed>w.begin || now>=w.reviewExpires)
        return {Action::ReviewExisting,Reason::Calibration,left,right};

    // A per-document exception is not permitted. Equal low scores do not
    // satisfy all correct replies. A separate audit is not same-turn proof.
    if (p.correctAnswers!=p.pairs || p.truncated || p.correctFields!=p.totalFields ||
        c->timedPairs!=p.pairs)
        return {Action::ReviewExisting,Reason::QualityState,left,right};
    return {Action::ReviewExisting,Reason::ResearchOnly,left,right};
}
} // namespace osc::research::ready
