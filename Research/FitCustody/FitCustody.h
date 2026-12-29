#pragma once
// CPU shadow only. Link AdmissionMetrics + MemoryEnvelope to the K32 ledger,
// never the default engine. No cache pointer, runtime dispatch or release API.
#include "AdmissionMetrics.h"
#include <array>
#include <cstdint>

namespace osc::research::fit {

using U = std::uint64_t;
using Hash = std::array<U,4>;
enum class Writer : unsigned { Off, Shadow, Fit };
struct Roots {
    Hash prefill, finalState, all64;
    U proposals, changedPrefill, changedDecode;
};

// Generated from the source-bound report or a clearly separate synthetic universe.
#include "FitPins.inc"

constexpr U MiB = U(1) << 20;
constexpr U row = 40 * 8 * (64 + 8 + 8 + 64 + 4 + 4);
constexpr U reserve = 2560 * row;
constexpr U cli = 33792 * row;
constexpr U logicalTail = 32768 * row;
constexpr U delta = cli - logicalTail;
constexpr U kvMax = 2560 * MiB;
constexpr U processExclusive = 12 * 1024 * MiB;
constexpr U groups = 2044 * 8 * 4;
constexpr U fitGroups = 32703 * 40 * 8 * 4;

// Charge the instrumented resident witness, four arrays in each of 40
// FitTaps, copied input and readback Data and the full allowed Metal set.
// Conservatively allow every selected coefficient array to persist in MLX.
// This is only a required component of route scratch, NEVER an upper bound.
constexpr U accounted(Writer w) {
    return 32768 + 40*128*(4+4+2+2) +
        (w == Writer::Off ? 20*groups : (84+92)*groups + 8*MiB) +
        (w == Writer::Fit ? 4*fitGroups : 0);
}
constexpr bool add(U& value, U extra) {
    if (extra > UINT64_MAX - value) return false;
    value += extra;
    return true;
}

// Values only, from the caller's separately authenticated operator/owner.
// Hash tags are complete SHA-256 identities, not shortened ledger handles.
struct Binding {
    OscMetricKey key{};
    U scope{}, owner{}, grant{}, allocation{}, scratch{};
    Writer mode{};
    unsigned question{};
    Hash binary{}, checkpoint{}, profile{}, prompt{};
    U pitch{}, usedPrefix{};
};
struct Opening {
    U device,reader,lease,generation,scope,owner,ledger,now;
};
struct Grant {
    Binding job{};
    U from{}, through{}; // half-open monotonic interval
    bool valid{};
};
struct End {
    Binding produced{}; // independently stamped by the producer at capture
    Hash prefill{}, promptAfter{}, finalState{}, all64{};
    U guards{}, proposals{}, selected{}, changedPrefill{}, changedDecode{};
    U active{}, delivered{};
    U verifiedWrites{}, consumed{}; // 680 layer writes and 63 feedback IDs
    bool drained{};
};
struct Retired {
    Binding job{};
    U ledger{}, kvBytes{}, scratchBytes{}, observedAt{};
    bool commandsDrained{}, viewsGone{}, scratchGone{};
};
enum class State { Empty, Attached, Cancelled, Finished, Discarded, Closed };
enum class Code { Invalid, Missing, KVShort, TotalShort, AwaitRetirement, ShadowOnly };
struct Estimate {
    Code code = Code::Invalid;
    U kv{}, total{};
    static constexpr bool authorized = false;
};

inline bool same(const OscMetricKey& a, const OscMetricKey& b) {
    return a.device==b.device && a.reader==b.reader && a.profile==b.profile &&
           a.lease==b.lease && a.generation==b.generation && a.ledger==b.ledger &&
           a.request==b.request && a.route==b.route;
}
inline bool same(const Binding& a, const Binding& b) {
    return same(a.key,b.key) && a.scope==b.scope && a.owner==b.owner &&
           a.grant==b.grant && a.allocation==b.allocation && a.scratch==b.scratch &&
           a.mode==b.mode && a.question==b.question && a.binary==b.binary &&
           a.checkpoint==b.checkpoint && a.profile==b.profile && a.prompt==b.prompt &&
           a.pitch==b.pitch && a.usedPrefix==b.usedPrefix;
}
inline bool registered(const Binding& a) {
    auto m=static_cast<unsigned>(a.mode);
    return m<3 && a.question<4 && a.binary==probe && a.checkpoint==checkpoint &&
           a.profile==profiles[m] && a.prompt==prompts[a.question] &&
           a.usedPrefix==0 && a.pitch==33792 && a.scope && a.owner && a.grant &&
           a.allocation && a.scratch && a.allocation!=a.scratch;
}
inline bool current(const Binding& a,const Grant& g,U now) {
    return g.valid && g.from && g.from<=now && now<g.through && same(a,g.job);
}
inline bool authentic(const Binding& a,const End& e) {
    if (!registered(a) || !same(a,e.produced)) return false;
    const auto& r=answers[a.question][static_cast<unsigned>(a.mode)];
    const bool work=a.mode!=Writer::Off, fit=a.mode==Writer::Fit;
    return e.verifiedWrites==680 && e.consumed==63 && e.drained && e.delivered==64 && e.active==32767 &&
           e.proposals==r.proposals && e.changedPrefill==r.changedPrefill &&
           e.changedDecode==r.changedDecode &&
           e.guards==(work ? 4480u : 0u) && e.proposals<=fitGroups &&
           (e.proposals>0)==work && e.selected==(fit ? e.proposals : 0) &&
           e.changedPrefill<=5120 && e.changedDecode<=5120 &&
           e.changedPrefill<=32*e.selected && e.changedDecode<=32*e.selected &&
           (e.changedPrefill>0)==fit && (e.changedDecode>0)==fit &&
           e.prefill==r.prefill && e.promptAfter==r.prefill &&
           e.finalState==r.finalState && e.all64==r.all64;
}

// One serial owner, one first request, at most one explicitly re-granted
// independent off-mode diagnostic after discarding a fit. Never adopt an old
// prefix (even a same-profile one) or infer retirement from a GPU completion.
class Custody final {
    State state_=State::Empty;
    const Opening first_;
    Binding held_{};
    U charged_{}, lastLedger_{}, lastTime_{}, expiry_{}, retiredAt_{};
    U grantFrom_{},grantThrough_{};
    bool fallback_=false;

    bool replacement(const Binding& a) const {
        const auto& o=held_;
        return !fallback_ && o.mode==Writer::Fit && a.mode==Writer::Off &&
               a.owner==o.owner && a.scope==o.scope && a.question==o.question &&
               a.key.device==o.key.device && a.key.reader!=o.key.reader &&
               a.key.profile!=o.key.profile && a.key.request!=o.key.request &&
               a.key.lease!=o.key.lease && a.key.generation>o.key.generation &&
               a.grant!=o.grant && a.allocation!=o.allocation && a.scratch!=o.scratch &&
               a.allocation!=o.scratch && a.scratch!=o.allocation;
    }
public:
    explicit Custody(Opening first) noexcept :
        first_(first),lastLedger_(first.ledger),lastTime_(first.now) {}
    Custody(const Custody&)=delete;
    Custody& operator=(const Custody&)=delete;
    State state() const { return state_; }
    U pendingKV() const {
        return state_==State::Attached || state_==State::Cancelled || state_==State::Finished ? cli : 0;
    }
    U pendingScratch() const { return charged_; }

    // currentBinding must be resolved from the actual reader independently
    // of the grant. The existing audited metric call describes the equivalent
    // logical 512-rounded project budget. Apply the CLI delta to BOTH totals.
    [[nodiscard]] Estimate observe(const Binding& a,const Grant& grant,
            const OscMetricCall& live,const OscMetricBounds* proof) noexcept {
        const auto& q=live.input;
        if (state_==State::Empty && (!first_.ledger || !first_.now ||
            first_.device!=a.key.device || first_.reader!=a.key.reader ||
            first_.generation!=a.key.generation || first_.lease!=a.key.lease ||
            first_.scope!=a.scope || first_.owner!=a.owner)) return {};
        if (state_==State::Closed || state_==State::Finished || state_==State::Attached ||
            (state_!=State::Empty && !replacement(a)) ||
            !registered(a) || !current(a,grant,live.nowNs) || !same(a.key,live.key) ||
            live.nowNs<lastTime_ || live.key.ledger<=lastLedger_ ||
            q.work!=OSC_KV_RUN || q.page_bytes!=16384 || q.prompt_tokens!=32704 ||
            q.output_limit!=64 || q.shared_rows || q.candidate_rows ||
            q.chat_reserve_bytes!=reserve || q.ceiling_bytes>kvMax ||
            !live.ceiling || live.ceiling>=processExclusive) return {};
        // Even a denied re-observation of the trusted ledger advances the
        // high-water mark. An older retirement receipt is no longer current.
        lastTime_=live.nowNs;
        lastLedger_=live.key.ledger;
        if (state_==State::Discarded && (grant.from<=retiredAt_ ||
            !proof || proof->issuedNs<=retiredAt_)) return {};
        const auto obs=osc_observe_memory(&live,proof);
        if (obs.status==OSC_METRIC_MISSING) return {Code::Missing};
        if (obs.status!=OSC_METRIC_CONFIRMED || !proof ||
            obs.kv.tail_bytes!=logicalTail || obs.kv.extra_bytes!=logicalTail) return {};
        bool priorKV=false,priorScratch=false;
        for (std::size_t i=0;i<proof->count;++i) {
            const auto& c=proof->charges[i];
            if (c.id==a.allocation || (c.id==a.scratch)!=(c.kind==OSC_METRIC_ROUTE)) return {};
            if (state_!=State::Empty) {
                if (c.id==held_.allocation) {
                    if (!pendingKV() || c.kind!=OSC_METRIC_PRIVATE || c.bytes!=cli) return {};
                    priorKV=true;
                }
                if (c.id==held_.scratch) {
                    if (!charged_ || c.kind!=OSC_METRIC_OTHER || c.bytes!=charged_) return {};
                    priorScratch=true;
                }
            }
        }
        if (state_==State::Cancelled && !(priorKV && priorScratch)) return {};
        // Other MLX, allocator, dispatch and audit scratch must have a
        // disjoint positive allowance, separately attested by the host.
        if (obs.addedScratch<=accounted(a.mode)) return {Code::Missing};
        U kv=obs.kv.required_bytes, total=obs.required;
        if (!add(kv,delta) || !add(total,delta)) return {};
        if (kv>q.ceiling_bytes) return {Code::KVShort,kv,total};
        if (total>live.ceiling) return {Code::TotalShort,kv,total};
        if (pendingKV()) return {Code::AwaitRetirement,kv,total};
        fallback_=state_==State::Discarded;
        held_=a;
        charged_=obs.addedScratch;
        grantFrom_=grant.from;
        grantThrough_=grant.through;
        expiry_=grant.through<proof->expiresNs ? grant.through : proof->expiresNs;
        state_=State::Attached;
        return {Code::ShadowOnly,kv,total};
    }

    // A failed validation burns the current attempt. Cancellation also wins
    // against a subsequent stale completion. Neither action refunds bytes.
    [[nodiscard]] bool cancel(const Binding& a) noexcept {
        if (state_!=State::Attached || !same(a,held_)) return false;
        state_=State::Cancelled;
        return true;
    }
    [[nodiscard]] bool finish(const Binding& a,const Grant& grant,U now,const End& result) noexcept {
        if (state_!=State::Attached || !same(a,held_)) return false;
        const bool success=now>=lastTime_ && now<expiry_ && current(a,grant,now) &&
                           grant.from==grantFrom_ && grant.through==grantThrough_ &&
                           authentic(a,result);
        state_=success ? State::Finished : State::Cancelled;
        if (now>lastTime_) lastTime_=now;
        return success;
    }

    // Retirement is an existing host ledger fact, never a request to free
    // memory. No balance or amount is returned for a caller to credit again.
    [[nodiscard]] bool reconcile(const Retired& a) noexcept {
        if (!pendingKV() || state_==State::Attached || !same(held_,a.job) ||
            a.ledger<=lastLedger_) return false;
        lastLedger_=a.ledger;
        if (a.observedAt<lastTime_) return false;
        lastTime_=a.observedAt;
        if (!a.commandsDrained || !a.viewsGone || !a.scratchGone ||
            a.kvBytes!=cli || a.scratchBytes!=charged_) return false;
        retiredAt_=a.observedAt;
        charged_=0;
        state_=state_==State::Cancelled && !fallback_ && held_.mode==Writer::Fit ?
               State::Discarded : State::Closed;
        return true;
    }
};
} // namespace osc::research::fit
