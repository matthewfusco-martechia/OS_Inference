// Temporary CPU bridge. Included source is pinned by the standalone CPU checker.
#include "Bridge.h"
#include "cpu.inc"

struct SwiftCPU {
    Storage bank;
    OscModel host{};
    bool entered=false;
};

SwiftCPU *make_cpu() { return new SwiftCPU; }
void drop_cpu(SwiftCPU *p) { delete p; }

bool drive_cpu(SwiftCPU *p, const U *ids, size_t n, U cut, U k,
               OscDynamicContext *trace, OscEmit emit, bool (*pending)(void *, U),
               bool (*after)(void *, U, U, bool)) {
    ASSERT(n==N && (cut==10 || cut==20 || cut==30) && (k==8 || k==16) && !p->entered);
    ++cases;
    auto& m=p->host;
    ASSERT(!m.paused && !m.projectDecoding && !m.dynamicSession);
    m.gpu=std::make_unique<Fake>(p->bank,Job{2,k,cut,false,Fault::none,0,0});
    m.weights.config=static_cast<Fake*>(m.gpu.get())->c;
    m.projectPrepared=true;
    p->entered=true;
    const bool ok=dynamicDecode(&m,{p->bank.shared,30720,Prefix},ids,n,p->bank.tail,Planes,Tail,
                                 19,64,emit,trace,pending,after);
    p->entered=false;
    return ok;
}

bool child_cpu(SwiftCPU *p, const U *ids,size_t n,bool alias,OscEmit emit,void *ctx) {
    auto& m=p->host;
    ASSERT(p->entered && m.paused && m.dynamicSession && !m.projectDecoding && n==160);
    OscBuffer chat[Planes];
    std::copy_n(p->bank.chat,Planes,chat);
    if (alias) chat[17].data=p->bank.tail[17].data;
    // First six synthetic values, then the recognized 151643 stop.
    return projectDecode(&m,{},ids,n,chat,Planes,512,151637,64,emit,ctx);
}

bool verify_cpu(SwiftCPU *p, const U *ids,size_t n,bool ok) {
    ++checks;
    const auto& m=p->host;
    const auto& g=*static_cast<Fake*>(m.gpu.get());
    if (p->entered || m.paused || m.dynamicSession || m.projectDecoding || g.active ||
        g.nextBegin!=g.finishes || g.outerBegins!=(ok?2u:1u) ||
        n!=(ok?64u:g.job.at) || !ids || ids[0]!=19) return false;
    for (bool b:g.commands) if (b) return false;
    for (U i=1;i<n;++i) {
        if (expected(p->bank,ids[i-1],i)!=ids[i]) return false;
        for (auto visits:g.visits[i-1]) if (visits!=1) return false;
    }
    if (!ok) for (U layer=0;layer<40;++layer)
        if (g.visits[n-1][layer]!=U(layer<g.job.cut)) return false;
    return true;
}
