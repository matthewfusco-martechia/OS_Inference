// Narrow, synchronous C ABI. Own no backing IDs, model, device or reservations.
#include "Policy.h"
#include <cstdint>

using namespace osc::research::adaptive;
using U = uint64_t;

namespace {
struct Call {
    const char *host, *power, *checkpoint, *tokenizer, *execution, *plan, *prompt;
    U ram, n, width, out, reused, page, kv, reserve, ceiling;
    U authorized, serialized, fallback, replay, thermal, pressure, loaded, forced;
    U device, reader, profile, lease, generation, ledger, request, route;
};
struct Charge { U id, bytes, kind; };
struct Lease {
    const char *build, *binary, *config, *reservedPrompt, *reservedConfig;
    U id, allocated, issued, expires, zero, count;
    U device, reader, profile, lease, generation, ledger, request, route;
    Charge costs[5];
};
struct Seen {
    const char *build, *binary, *config, *prompt, *predictions, *marker;
    U alt, kv, reuse, tokens, admitted, start, first;
    U device, reader, profile, lease, generation, ledger, request, route;
};
struct Result {
    U action, cause, orig[5], alt[5], matched;
};
template<class T> OscMetricKey key(const T& x) {
    return {x.device,x.reader,x.profile,x.lease,x.generation,x.ledger,x.request,x.route};
}
template<class T> osc::evidence::Route route(const T& x) {
    return {x.build,x.binary,x.config};
}
void copy(U (&dest)[5], const Limits& x) {
    dest[0]=x.status; dest[1]=x.extraKV; dest[2]=x.kv; dest[3]=x.total; dest[4]=x.process;
}
}  // namespace

// Caller validates all integer ranges and printable non-null ASCII strings.
// Only private, cold KV RUN requests. The measured binary adds a separate
// 1024 rows on top of this live project plan, accounted in Policy.cpp.
extern "C" bool rehearsal(const Call& c, const Lease (&bounds)[2], U now,
                         const Seen* seen, Result& out, U bytes) noexcept {
    if (bytes != sizeof(Call)+2*sizeof(Lease)+sizeof(Seen)+sizeof(Result)) return false;
    Request r{};
    r.env = {c.host,c.power,c.checkpoint,c.tokenizer,c.execution,c.plan,c.prompt,
             c.ram,uint32_t(c.width),uint32_t(c.reused),bool(c.authorized),bool(c.serialized),
             bool(c.fallback),bool(c.replay),bool(c.thermal),bool(c.pressure),bool(c.loaded),bool(c.forced)};
    auto& l = r.live;
    l.key=key(c); l.nowNs=now; l.ceiling=c.ceiling;
    l.input = {c.kv,c.reserve,0,0,0,uint32_t(c.page),uint32_t(c.n),uint32_t(c.out),0,0,OSC_KV_RUN};
    l.accepted=osc_project_budget(&l.input,&l.observed);
    OscMetricBounds b[2]{};
    OscMetricCharge charges[2][5]{};
    for (int i=0; i<2; ++i) {
        const Lease& src=bounds[i];
        if (src.count>5 || src.zero>OSC_METRIC_ALL) return false;
        for (U j=0; j<src.count; ++j) {
            const auto& x=src.costs[j];
            if (x.kind>OSC_METRIC_ALL) return false;
            charges[i][j]={x.id,x.bytes,uint32_t(x.kind)};
        }
        b[i]={key(src),src.issued,src.expires,c.ceiling,l.input,charges[i],size_t(src.count),uint32_t(src.zero)};
        (i ? r.alternative:r.original)={route(src),src.id,src.allocated,&b[i],
                                        src.reservedPrompt,src.reservedConfig};
    }
    const auto d=advise(r);
    out = {};
    out.action=U(d.action); out.cause=U(d.cause);
    copy(out.orig,d.original); copy(out.alt,d.alternative);
    if (seen && d.action==Disposition::Compare) {
        const auto& x=*seen;
        if (x.alt>1) return false;
        const auto a=x.alt ? Arm::Alternative : Arm::Original;
        // The owner validates its consumed lease immediately before spawn.
        // The fixed control only exposes a relative TTFT, never a host epoch.
        const Execution e{key(x),route(x),x.prompt,x.predictions,x.marker,
                          x.kv,uint32_t(x.reuse),uint32_t(x.tokens),x.admitted,x.start,x.first};
        out.matched=audit(r,a,e).consistent;
    }
    return true;
}
