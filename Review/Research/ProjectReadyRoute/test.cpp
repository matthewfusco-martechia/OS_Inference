// Coordinator-only CPU fixture. No launch or device entry point.
#include "ReadyRoute.h"
#include <cstdio>
#include <cstdlib>

namespace {
namespace r = osc::research::ready;
namespace a = osc::research::adaptive;
using r::Action;
using r::Reason;
using r::U;
constexpr U MiB = 1ULL<<20;
unsigned checks=0;

void check(bool ok, int line) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr,"ReadyRoute failure at line %d\n",line);
        std::exit(1);
    }
}
#define CHECK(x) check((x),__LINE__)

struct Sim {
    a::Request q{};
    r::Window w{};
    OscMetricBounds leases[2]{};
    OscMetricCharge charges[2][4]{};
    Sim(const Sim&)=delete;
    explicit Sim(const r::Card& c) {
        const auto& p=osc::evidence::profiles[c.n==8192 ? 0 : 1];
        const auto prompt=c.dictionary ? p.dictionary.prompt : p.logbook.prompt;
        auto& h=q.env;
        h.host=p.host; h.power=p.power; h.ramBytes=p.ramBytes; h.chunkWidth=p.width;
        h.checkpoint=p.checkpoint; h.tokenizer=p.tokenizer; h.execution=p.execution;
        h.plan=p.plan; h.prompt=prompt; h.loaded=true; h.authorized=true;
        h.offlineReplay=h.greedyForced64=h.thermalOK=h.pressureOK=h.serialized=h.fallbackChecked=true;
        auto& l=q.live;
        l.key={1,2,3,4,5,6,U(100)+c.slot,8};
        l.nowNs=30; l.ceiling=r::cap-1;
        l.input={r::kvCap,r::chat,0,0,0,16384,p.n,64,0,0,OSC_KV_RUN};
        l.accepted=osc_project_budget(&l.input,&l.observed);
        for (unsigned i=0;i<2;++i) {
            auto k=l.key;
            k.route+=i;
            charges[i][0]={1,r::mapBytes,OSC_METRIC_MODEL};
            charges[i][1]={2,320*MiB,OSC_METRIC_FIXED};
            charges[i][2]={3,64*MiB,OSC_METRIC_FOREGROUND};
            charges[i][3]={k.route,(i ? 1536 : 1280)*MiB,OSC_METRIC_ROUTE};
            leases[i]={k,20,50,l.ceiling,l.input,charges[i],4,
                       OSC_METRIC_ALL^(OSC_METRIC_MODEL|OSC_METRIC_FIXED|OSC_METRIC_FOREGROUND|OSC_METRIC_ROUTE)};
            const auto v=i ? p.current : p.original;
            (i ? q.alternative : q.original)={v,k.route,p.allocatedKV,&leases[i],prompt,v.config};
        }
        w.original=l.key; w.alternative=q.alternative.id;
        w.slot=c.slot; w.ticket=c.ticket; w.prompt=prompt;
        w.arm=c.alt ? a::Arm::Alternative : a::Arm::Original;
        w.selectedBinary=(c.alt ? p.current : p.original).binary;
        w.geometry={40,40,8,128,4,64,64,c.pitch,c.n/p.width};
        w.shardMappings=r::mapped;
        w.held=w.descriptors=w.untouched=w.boundsVerified=w.attested=true;
        w.begin=25; w.end=28; w.pressure=32; w.swaps=w.baselineSwap=1;
        w.freePages=(16ULL<<30)/r::page; w.secured=14ULL<<30;
        w.headroom=128*MiB; w.readyBytes=r::mapBytes;
        w.stamp=r::stamp; w.summary=r::summary; w.reviewed=10;
        w.reviewExpires=60; w.reviewEpoch=w.currentEpoch=3;
    }
};
void exercise(const r::Card& c) {
    Sim s(c);
    CHECK(a::advise(s.q).action==a::Disposition::Compare);
    auto result=r::review(s.q,s.w);
    CHECK(result.action==Action::ReviewExisting && result.reason==Reason::QualityState);
    const U stock=c.n==8192 ? 10753196032ULL : 11862065152ULL;
    const U alt=stock+256*MiB;
    CHECK(result.originalDemand==stock && result.alternativeDemand==alt);
    auto w=s.w;
    auto verify=[&](Action a0,Reason why) {
        const auto x=r::review(s.q,w);
        CHECK(x.action==a0 && x.reason==why);
        w=s.w;
    };
    w.secured=stock-1; verify(Action::Defer,Reason::StockFit);
    w.secured=stock; verify(Action::ReviewExisting,Reason::AlternativeFit);
    w.secured=alt-1; verify(Action::ReviewExisting,Reason::AlternativeFit);
    w.secured=alt; verify(Action::ReviewExisting,Reason::QualityState);
    w.freePages=stock/r::page-1; verify(Action::Defer,Reason::StockFit);
    w.freePages=alt/r::page; verify(Action::ReviewExisting,Reason::QualityState);
    w.modelBacking=1; w.secured=alt-r::mapBytes;
    verify(Action::ReviewExisting,Reason::QualityState);
    w.modelBacking=2; verify(Action::Reject,Reason::Invalid);
    w.headroom=UINT64_MAX; verify(Action::Reject,Reason::Invalid);
    w.headroom=3ULL<<30; verify(Action::Defer,Reason::StockFit);
    w.readyBytes+=320*MiB+1; verify(Action::Reject,Reason::Invalid);
    w.swaps++; verify(Action::Defer,Reason::Telemetry);
    w.pressure=31; verify(Action::Defer,Reason::Telemetry);
    w.held=false; verify(Action::Reject,Reason::Invalid);
    w.descriptors=false; verify(Action::Reject,Reason::Invalid);
    w.boundsVerified=false; verify(Action::Reject,Reason::Invalid);
    w.untouched=false; verify(Action::Reject,Reason::Invalid);
    w.attested=false; verify(Action::Reject,Reason::Invalid);
    w.slot=1; verify(Action::Reject,Reason::Invalid);
    w.original.request++; verify(Action::Reject,Reason::Invalid);
    w.original.generation++; verify(Action::Reject,Reason::Invalid);
    w.ticket="another attempt"; verify(Action::Reject,Reason::Invalid);
    w.arm=c.alt ? a::Arm::Original : a::Arm::Alternative; verify(Action::Reject,Reason::Invalid);
    w.selectedBinary="other"; verify(Action::Reject,Reason::Invalid);
    w.geometry[5]=32; verify(Action::Reject,Reason::Invalid);
    w.geometry[7]-=1024; verify(Action::Reject,Reason::Invalid);
    w.shardMappings[0]--; verify(Action::Reject,Reason::Invalid);
    w.stamp="other"; verify(Action::ReviewExisting,Reason::Calibration);
    w.currentEpoch++; verify(Action::ReviewExisting,Reason::Calibration);
    w.reviewExpires=s.q.live.nowNs; verify(Action::ReviewExisting,Reason::Calibration);
    w.begin=19; verify(Action::Reject,Reason::Invalid);
    s.q.env.reused=1; verify(Action::Reject,Reason::Prior); s.q.env.reused=0;
    s.q.env.host="Apple M4"; verify(Action::Reject,Reason::Prior); s.q.env.host="Apple M5 Pro";
    s.q.env.pressureOK=false; verify(Action::Defer,Reason::Prior); s.q.env.pressureOK=true;
    s.q.live.nowNs=50; verify(Action::Reject,Reason::Prior);
    s.leases[0].expiresNs=s.leases[1].expiresNs=1000000000;
    s.w.reviewExpires=1000000000;
    s.q.live.nowNs=s.w.begin+r::maxAge;
    w=s.w; verify(Action::ReviewExisting,Reason::QualityState);
    s.q.live.nowNs++; verify(Action::Defer,Reason::Telemetry);
}
} // namespace

int main() {
    for (const auto& c : r::cards) exercise(c);
    std::printf("ReadyRoute checks=%u slots=%zu dispatch=0\n",checks,r::cards.size());
}
