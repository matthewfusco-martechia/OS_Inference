#include "Harness.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unistd.h>
#include <vector>

extern "C" bool osc_project_budget_k32(const OscProjectBudgetInput *,OscProjectBudget *);
struct OscModel {};
namespace {
using namespace osc::research::live;
constexpr uint32_t pitch=30720, active=30660, span=2044, n=32704;
constexpr uint64_t row=TEST_ROW, extent=row*pitch, reserved=row*33280;
constexpr bool keys=row==48640;
static_assert((keys || row==46080) && span*15==active && n-span==active);
constexpr char scope[]="public-test";
OscModel metadata;

// One synchronous borrow, valid only while the original bridge owns the
// watched registration. No second CREATE, watch, take or unmap in this file.
const OscPrefixWatch *borrowed=nullptr;
OscPrefixKey observed{};

Snapshot root() {
    Snapshot s{};
    s.current={1,2,3,4,5,6,7,8,keys?narrow:original,keys?sharedKeys:combined};
    constexpr unsigned meta=keys?8:4;
    s.layout={16384,40,8,128,4,keys?32u:64u,64,uint32_t(row),{64,meta,meta,64,4,4}};
    s.serial=true;
    s.ledger=7;
    s.nowNs=50;
    s.ceilingTotal=(4ULL<<30)-1;
    s.ceilingKV=2560ULL<<20;
    s.owners={21,22,23};
    return s;
}

struct Fixture final : OscPrefixBridge {
    Snapshot s=root();
    OscLiveTicket t{};
    std::array<uint32_t,n> ids{};
    bool debited=false,aborted=false,allow=false,paid=false;
    unsigned lookups=0,reconciles=0;
    // Artificial reservations for this fixture only. The nonzero model
    // bucket is symbolic. No loaded model or inferred scratch guarantee.
    const OscMetricCharge charges[4]={{11,16384,OSC_METRIC_MODEL},
        {12,256ULL<<20,OSC_METRIC_FIXED},{13,64ULL<<20,OSC_METRIC_ROUTE},
        {14,128ULL<<20,OSC_METRIC_FOREGROUND}};
    OscMetricBounds bounds{};
    Fixture():OscPrefixBridge(root()) {
        for (uint32_t i=0;i<n;++i) ids[i]=1000+i;
    }
    bool holdsReader(const Snapshot&) noexcept override { return !debited && !lookups; }
    bool snapshot(Snapshot& out) noexcept override { out=s; return debited && !paid; }
    bool permitsMapping(const Claim& claim,const OscModel *m,const char *tag,const uint32_t *p,
                        size_t count,uint32_t width) noexcept override {
        return debited && !aborted && !borrowed && claim.serial==t.serial &&
               m==&metadata && std::strcmp(scope,tag)==0 && count==active && width==span &&
               p==ids.data();
    }
    bool observe(const OscLiveRequest& req,const uint32_t *p,bool consuming,Evidence& out) noexcept override {
        if (p!=ids.data() || debited || lookups!=unsigned(consuming) || req.slot!=0) return false;
        ++lookups;
        const auto& i=s.current;
        Job j{i,s.ledger,24,25,s.owners[0],26,0,n,64,OSC_KV_CREATE,27,active};
        out.state=s;
        out.call={j,{j,40,90,true}};
        out.assets={100,101,102};
        constexpr uint32_t zero=OSC_METRIC_ALL ^ (OSC_METRIC_MODEL|OSC_METRIC_FIXED|
                                                  OSC_METRIC_ROUTE|OSC_METRIC_FOREGROUND);
        bounds={{i.device,i.reader,i.profile,i.lease,i.generation,s.ledger,24,25},
                 40,90,s.ceilingTotal,req.input,charges,4,zero};
        out.call.bounds=&bounds;
        out.call.reservedFor=j;
        return true;
    }
    bool acquire(const Claim& c,const Evidence&,const Result& r) noexcept override {
        if (lookups!=2 || debited || r.status!=Status::WithinBounds ||
            c.kv!=reserved || c.total!=r.requiredTotal || r.kv.required_bytes!=row*35840) return false;
        debited=true;
        return true;
    }
    uint64_t current(const Claim&) noexcept override { return debited && !aborted ? s.nowNs : 0; }
    bool mayDetach(const Identity&,const OscLiveHeld&,uint32_t) noexcept override { return false; }
    Ack reconcile(const Identity& i,const Settlement& c,const Observation& proof) noexcept override {
        ++reconciles;
        if (!allow || !aborted || paid || reconciles!=2 || c.serial!=t.serial || c.ledger!=7 ||
            c.pendingBytes!=reserved || c.outer.active || c.child.serial ||
            proof.state!=osc::research::prefix::State::Retired || proof.retiredPrefix!=extent ||
            proof.pendingKV!=2560*row || proof.attachedKV || i.scope!=6) return {};
        // This metadata-only fixture has never allocated any private tail.
        // Its explicit empty reservation proof has no production meaning.
        paid=true;
        return {i.reader,i.generation,c.serial,++s.ledger,c.pendingBytes};
    }
    bool begin() {
        if (getpagesize()!=16384 || !osc_live_bind(gate(),row,s.ceilingKV,s.layout.page)) return false;
        OscLiveRequest req{};
        auto& q=req.input;
        q.work=OSC_KV_CREATE;
        q.page_bytes=16384;
        q.ceiling_bytes=s.ceilingKV;
        q.chat_reserve_bytes=2560*row;
        q.prompt_tokens=n;
        q.output_limit=64;
        q.shared_rows=q.candidate_rows=active;
        return (keys?osc_project_budget_k32:osc_project_budget)(&q,&req.budget) &&
            osc_live_begin(gate(),&req,ids.data(),n,&t)==OSC_LIVE_BEGIN &&
            lookups==2 && debited && t.prefix==101 && t.serial==1;
    }
};
std::unique_ptr<Fixture> actor;
bool attempted=false;
constexpr size_t stride(size_t i) { return i%3==0?64:(keys && i%6<3 ? 8:4); }

// Unique nonzero word for each (plane, head, active token, lane). Padding
// has no generated value and is required to be zero in both physical reads.
uint32_t word(size_t plane,unsigned head,unsigned token,unsigned lane) {
    return (uint32_t(plane+1)<<24)|(head<<21)|(token<<4)|lane;
}

bool fill(OscProjectPrefix *p) {
    if (osc_project_capacity(p)!=pitch || osc_project_bytes(p)!=extent) return false;
    std::vector<uint32_t> layer(span*(row/40)/4);
    for (unsigned c=0;c<15;++c) {
        for (unsigned l=0;l<40;++l) {
            size_t pos=0;
            for (unsigned i=6*l;i<6*l+6;++i)
                for (unsigned h=0;h<8;++h)
                    for (unsigned r=0;r<span;++r)
                        for (unsigned u=0;u<stride(i)/4;++u)
                            layer[pos++]=word(i,h,c*span+r,u);
            if (pos!=layer.size() || !osc_project_import(p,scope,c,l,layer.data(),4*pos)) return false;
        }
    }
    return osc_project_seal(p,scope) &&
           osc_project_match(p,scope,actor->ids.data(),n,active,span)==active;
}
} // namespace

// Compile PrefixBridge.cpp alone with the external call named here. Forward
// every argument to the unmodified native constructor. Observe, never take.
extern "C" OscProjectPrefix *joint_observe_create(const OscModel *m,const char *tag,
    const uint32_t *ids,size_t count,uint32_t width,OscPrefixWatch *w,OscPrefixKey k) {
    if (borrowed) std::abort();
    OscProjectPrefix *result=osc_prefix_create_observed(m,tag,ids,count,width,w,k);
    borrowed=w;
    observed=k;
    return result;
}

extern "C" OscProjectPrefix *joint_create() {
    if (attempted) return nullptr;
    attempted=true;
    try {
        actor=std::make_unique<Fixture>();
        if (!actor->begin()) return nullptr;
        auto *p=osc_prefix_bridge_create(actor.get(),actor->gate(),actor->t,
                                         &metadata,scope,actor->ids.data(),active,span);
        std::unique_ptr<OscProjectPrefix,decltype(&osc_project_destroy)> holder(p,osc_project_destroy);
        if (!p || !borrowed || observed.bytes!=extent || observed.prefix!=actor->t.prefix ||
            observed.serial!=actor->t.serial || observed.scope!=actor->t.scope ||
            observed.reader!=actor->t.reader || observed.generation!=actor->t.generation ||
            !fill(p)) return nullptr;
        return holder.release();
    } catch (...) { return nullptr; }
}

extern "C" bool joint_verify(size_t i,const void *data,size_t bytes) {
    if (i>=240 || !data || bytes!=pitch*8*stride(i)) return false;
    const auto *p=static_cast<const uint8_t*>(data);
    for (unsigned h=0;h<8;++h)
        for (unsigned r=0;r<pitch;++r)
            for (unsigned u=0;u<stride(i)/4;++u) {
                uint32_t got;
                std::memcpy(&got,p,sizeof(got));
                if (got!=(r<active ? word(i,h,r,u):0)) return false;
                p+=sizeof(got);
            }
    return true;
}

extern "C" bool joint_abort() {
    if (!actor || actor->aborted || !osc_live_abort(actor->gate(),actor->t)) return false;
    actor->aborted=true;
    return !osc_live_abort(actor->gate(),actor->t) && !actor->gate()->settle() &&
           actor->gate()->pending().pendingBytes==reserved && !actor->reconciles;
}
extern "C" int joint_record(OscPrefixRecord *r) {
    if (!actor || !borrowed) return OSC_PREFIX_INVALID;
    auto wrong=observed;
    ++wrong.generation;
    if (osc_prefix_inspect(borrowed,wrong,r)!=OSC_PREFIX_INVALID) return OSC_PREFIX_INVALID;
    return osc_prefix_inspect(borrowed,observed,r);
}
extern "C" bool joint_progress(const OscBridgeCursor *c,OscBridgeReport *out) {
    if (!actor || !actor->aborted || actor->paid || actor->gate()->settle()) return false;
    OscLiveHeld held{};
    return osc_prefix_bridge_progress(actor.get(),actor->gate(),&held,c,out);
}
extern "C" bool joint_allow_reconcile() {
    if (!actor || actor->allow || actor->reconciles!=1 || actor->paid ||
        actor->gate()->pending().pendingBytes!=reserved) return false;
    actor->allow=true;
    return true;
}
extern "C" bool joint_finish() {
    if (!actor || !actor->paid || !actor->aborted || actor->lookups!=2 ||
        actor->reconciles!=2 || actor->s.ledger!=8 ||
        actor->gate()->pending().serial || !actor->clear() ||
        !osc_prefix_bridge_stop(actor.get(),actor->gate()) ||
        actor->clear() || osc_live_current(actor->gate(),actor->t)) return false;
    borrowed=nullptr;
    actor.reset();
    return true;
}
