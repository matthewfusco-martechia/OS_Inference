#include "PrefixBridge.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

struct OscModel {};
static OscModel metadata;
#include "GateFixture.inc"

namespace {
std::mutex pages;
std::map<void*,size_t> livePages;
unsigned mapped=0,unmapped=0;
bool failMap=false;
}

// The callback sees the full logical extent. The test owns just one page
// per live mapping, never a contiguous model-sized allocation.
extern "C" int release_fixture_page(void *base,size_t length) {
    std::lock_guard<std::mutex> lock(pages);
    auto it=livePages.find(base);
    if (it==livePages.end() || it->second!=length) std::abort();
    livePages.erase(it);
    ++unmapped;
    return ::munmap(base,getpagesize());
}

struct OscProjectPrefix {
    osc::drain::Owner owner;
    void *data;
    OscProjectPrefix(OscPrefixWatch *w,OscPrefixKey k):owner(w,k) {
        owner.plan(k.bytes);
        if (failMap) { owner.mapFailed(12); throw std::bad_alloc(); }
        data=::mmap(nullptr,getpagesize(),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        CHECK(data!=MAP_FAILED);
        std::lock_guard<std::mutex> lock(pages);
        CHECK(livePages.emplace(data,k.bytes).second);
        owner.mapped(data);
        ++mapped;
    }
};

// Only the native allocation entry is substituted. The bridge, planner,
// original observer and both finalizer families execute their real code.
extern "C" OscProjectPrefix *osc_prefix_create_observed(const OscModel *m,const char *scope,
    const uint32_t *ids,size_t n,uint32_t width,OscPrefixWatch *w,OscPrefixKey key) {
    CHECK(m==&metadata && scope && ids && n==30660 && width==2044 && w);
    CHECK(key.bytes==30720*G || key.bytes==30720*K);
    try { return new OscProjectPrefix(w,key); }
    catch (...) { return nullptr; }
}

namespace {
using Cursor=OscBridgeCursor;
using Report=OscBridgeReport;
struct View {
    std::shared_ptr<OscPrefixBorrow> mlx,metal;
    void *ptr;
    explicit View(OscProjectPrefix& p):mlx(p.owner.borrow(false,p.data,16),osc_prefix_dispose),
        metal(p.owner.borrow(true,p.data,16),osc_prefix_dispose),ptr(p.data) {
        CHECK(mlx && metal);
        osc_prefix_wrapped(mlx.get(),true);
        osc_prefix_wrapped(metal.get(),true);
    }
    void ml() {
        osc_prefix_return_mlx(mlx.get());
        mlx.reset();
    }
    void gpu(bool wrong=false) {
        osc::drain::returned(metal.get(),ptr,wrong?15:16);
    }
};
struct Client {
    Reader r;
    Owner& o;
    OscLiveGate& gate;
    uint64_t row;
    explicit Client(uint64_t size=G,uint64_t scope=6):r(size,limit,12ULL<<30,scope),
        o(r.owner),gate(r.gate),row(size) {}
    bool clear() { return osc_prefix_bridge_clear(&o,&gate); }
    OscLiveTicket begin(unsigned i) {
        OscLiveTicket t{};
        CHECK(r.begin(o.incoming(i),t)==OSC_LIVE_BEGIN);
        CHECK(!clear());
        return t;
    }
    OscProjectPrefix *create(OscLiveTicket t) {
        return osc_prefix_bridge_create(&o,&gate,t,&metadata,o.scopeName(),o.prompt.data(),hit,2044);
    }
    Report progress(const Cursor *c=nullptr) {
        Report out{};
        CHECK(osc_prefix_bridge_progress(&o,&gate,&o.held,c,&out));
        return out;
    }
    void stale(Cursor c) {
        const auto a=o.acknowledgements;
        const auto old=gate.pending().serial;
        Report out{};
        out.observedPrefix=42;
        CHECK(!osc_prefix_bridge_progress(&o,&gate,&o.held,&c,&out));
        CHECK(!out.observedPrefix && !out.status);
        CHECK(a==o.acknowledgements && old==gate.pending().serial);
    }
    void blocked() {
        OscLiveTicket t{};
        const auto a=o.acknowledgements;
        const auto b=o.debits;
        CHECK(!clear() && !gate.settle());
        CHECK(r.begin(o.incoming(0),t)==OSC_LIVE_DEFER && !t.serial);
        CHECK(a==o.acknowledgements && b==o.debits);
    }
    void pair(OscLiveTicket a,unsigned slot) {
        CHECK(!gate.settle() && progress().status==OSC_BRIDGE_HELD);
        r.pause();
        auto chat=begin(2);
        r.publish(chat,o.incoming(2),7);
        o.s.paused.reset();
        r.publish(a,o.incoming(slot),28);
        blocked();
        CHECK(progress().status==OSC_BRIDGE_CLEAR && clear());
        auto b=begin(1-slot);
        r.publish(b,o.incoming(1-slot),21);
        CHECK(progress().status==OSC_BRIDGE_CLEAR);
        auto replacement=begin(slot);
        r.publish(replacement,o.incoming(slot),11);
        CHECK(gate.pending().pendingBytes==2560*row);
        o.stuck=true;
        CHECK(progress().status==OSC_BRIDGE_HELD);
        blocked();
        o.stuck=false;
        CHECK(progress().status==OSC_BRIDGE_CLEAR && clear());
    }
    Cursor detach() {
        CHECK(!osc_live_detach(&gate,&o.held,8));
        o.permission=false;
        CHECK(!osc_live_detach(&gate,&o.held,11));
        o.permission=true;
        CHECK(osc_live_detach(&gate,&o.held,11));
        o.held=gate.pending().after;
        o.update();
        o.proofRequired=true;
        auto first=progress();
        CHECK(first.status==OSC_BRIDGE_POLL && first.gatePending==35840*row);
        CHECK(!first.observedPrefix && first.attachedChat==512*row && first.otherPending==5120*row);
        CHECK(first.privateFallbackRequired==71680*row && first.kvShort);
        return first.cursor;
    }
};

void shared(uint64_t row) {
    Client h(row);
    Cursor stale{};
    for (unsigned slot=0;slot<2;++slot) {
        auto a=h.begin(slot);
        std::unique_ptr<OscProjectPrefix> mapping(h.create(a));
        CHECK(mapping && !h.create(a));
        View v(*mapping);
        h.pair(a,slot);
        auto poll=h.detach();
        auto wrong=h.o.held;
        ++wrong.chat.id;
        Report no{};
        CHECK(!osc_prefix_bridge_progress(&h.o,&h.gate,&wrong,&poll,&no));
        CHECK(!no.status && !no.observedPrefix);
        if (slot) h.stale(stale);
        const auto ack=h.o.acknowledgements;
        mapping.reset();
        h.blocked();
        CHECK(h.progress(&poll).status==OSC_BRIDGE_POLL);
        auto bad=poll;
        ++bad.ledger;
        h.stale(bad);
        bad=poll; ++bad.generation;
        h.stale(bad);
        bad=poll; ++bad.scope;
        h.stale(bad);
        bad=poll; ++bad.transition;
        h.stale(bad);
        bad=poll; ++bad.phase;
        h.stale(bad);
        if (!slot) v.ml(); else { v.gpu(); v.metal.reset(); }
        CHECK(h.progress(&poll).status==OSC_BRIDGE_POLL);
        if (!slot) {
            v.gpu();
            CHECK(h.progress(&poll).status==OSC_BRIDGE_POLL); // callback alone
            std::thread cleanup([&]{v.metal.reset();});
            cleanup.join();
        } else v.ml();
        // Last callback and successful munmap, but no synchronous owner step.
        h.blocked();
        CHECK(h.progress().status==OSC_BRIDGE_POLL); // query is not consumption
        CHECK(h.o.acknowledgements==ack);
        auto take=h.progress(&poll);
        CHECK(take.status==OSC_BRIDGE_PROOF && take.observedPrefix==30720*row);
        CHECK(take.gatePending==35840*row && take.otherPending==5120*row && take.attachedChat==512*row);
        CHECK(take.privateFallbackRequired==40960*row && !take.kvShort);
        h.stale(poll);
        h.blocked();
        CHECK(h.progress().status==OSC_BRIDGE_PROOF && !h.progress().observedPrefix);
        h.o.stuck=true;
        auto noAck=h.progress(&take.cursor);
        CHECK(noAck.status==OSC_BRIDGE_PROOF && !noAck.observedPrefix);
        h.blocked();
        h.o.stuck=false;
        auto settled=h.progress(&take.cursor);
        CHECK(settled.status==OSC_BRIDGE_CLEAR && !settled.observedPrefix && h.clear());
        CHECK(h.o.certified==slot+1 && !h.gate.pending().serial);
        h.stale(take.cursor);
        stale=take.cursor;
        h.o.proofRequired=false;
        ++h.o.revision;
    }
}

void scopes() {
    Client a(K,6),b(K,9);
    auto u=a.begin(0),v=b.begin(0);
    CHECK(u.serial==v.serial && u.scope!=v.scope);
    CHECK(!osc_prefix_bridge_create(&a.o,&b.gate,u,&metadata,"one",a.o.prompt.data(),hit,2044));
    CHECK(!a.create(v) && !b.create(u));
    CHECK(!osc_prefix_bridge_clear(&a.o,&b.gate));
    CHECK(!osc_prefix_bridge_stop(&a.o,&b.gate));
    std::unique_ptr<OscProjectPrefix> am(a.create(u)),bm(b.create(v));
    CHECK(am && bm && am->data!=bm->data);
    View av(*am),bv(*bm);
    a.pair(u,0);
    b.pair(v,0);
    auto x=a.detach(),y=b.detach();
    am.reset();
    bm.reset();
    a.stale(y); b.stale(x);
    x.scope=y.scope;
    b.stale(x); // even the same serial, generation and edited numeric scope
    av.ml(); av.gpu(); av.metal.reset();
    bv.ml();
    CHECK(b.progress(&y).status==OSC_BRIDGE_POLL);
    b.blocked();
    const auto old=a.progress();
    const auto released=a.progress(&old.cursor);
    CHECK(released.status==OSC_BRIDGE_PROOF);
    CHECK(a.progress(&released.cursor).status==OSC_BRIDGE_CLEAR);
    CHECK(!b.o.certified && b.progress(&y).status==OSC_BRIDGE_POLL);
    // Cancel the host after detach. A late valid finalizer does not forgive B.
    CHECK(osc_prefix_bridge_stop(&b.o,&b.gate));
    CHECK(!osc_prefix_bridge_stop(&b.o,&b.gate));
    bv.gpu(); bv.metal.reset();
    b.stale(y);
    CHECK(!b.gate.settle() && !b.o.certified && !b.clear());
    CHECK(b.gate.pending().pendingBytes==36352*K);
}

void faults() {
    for (int i=0;i<6;++i) {
        Client h;
        auto t=h.begin(0);
        failMap=i==0;
        std::unique_ptr<OscProjectPrefix> m(h.create(t));
        CHECK(bool(m)!=failMap);
        failMap=false;
        std::unique_ptr<View> view;
        if (m) view=std::make_unique<View>(*m);
        CHECK(osc_live_abort(&h.gate,t) && !osc_live_abort(&h.gate,t));
        h.o.proofRequired=true;
        auto p=h.progress();
        CHECK(p.status==OSC_BRIDGE_POLL && p.gatePending==33280*G);
        m.reset();
        if (view) {
            view->ml();
            if (i==1) {
                view->gpu(true); // wrong length does not return the view
                CHECK(!h.gate.settle() && !h.o.acknowledgements);
            }
            view->gpu(); // now safe to unmap, but any earlier error must quarantine
            view->metal.reset();
        }
        h.blocked();
        if (i==2) ++h.o.s.ledger;
        if (i==3) ++h.o.s.current.lease;
        auto e=h.progress(&p.cursor);
        if (i<4) {
            CHECK(e.status==OSC_BRIDGE_STOPPED && !e.observedPrefix);
            h.stale(p.cursor);
        } else {
            CHECK(e.status==OSC_BRIDGE_PROOF && e.observedPrefix==30720*G);
            CHECK(e.otherPending==2560*G && !e.attachedChat);
            if (i==4) h.o.overrideAck={2,5,p.cursor.transition,p.cursor.ledger,33280*G};
            auto outcome=h.progress(&e.cursor);
            CHECK(outcome.status==(i==4?OSC_BRIDGE_STOPPED:OSC_BRIDGE_CLEAR));
            h.stale(e.cursor);
        }
        CHECK(h.o.certified==unsigned(i==5));
        CHECK(h.clear()==(i==5));
    }
}

void denied() {
    for (int i=0;i<6;++i) {
        Client h;
        auto t=h.begin(0);
        auto ids=h.o.prompt;
        if (!i) ids[hit-1]^=1;
        h.o.cancelAfterPermit=i==3;
        OscModel foreign;
        CHECK(!osc_prefix_bridge_create(&h.o,&h.gate,t,i==1?&foreign:&metadata,
              i==2?"foreign":"one",ids.data(),i==4?hit-1:hit,i==5?2048:2044));
        CHECK(osc_live_abort(&h.gate,t));
        CHECK(!h.gate.settle() && !h.clear() && !h.o.certified);
    }
    Client h;
    h.o.fault=MissingBounds;
    OscLiveTicket t{};
    CHECK(h.r.begin(h.o.incoming(0),t)!=OSC_LIVE_BEGIN);
    CHECK(!t.serial && !h.o.debits && !h.create(t));
}

void drift() {
    Client h;
    auto t=h.begin(0);
    std::unique_ptr<OscProjectPrefix> m(h.create(t));
    CHECK(m);
    h.pair(t,0);
    auto c=h.detach();
    m.reset();
    // The actor has a legitimate original chat. The owner ledger silently
    // substituted a same-size chat. Neither the take nor settlement may run.
    ++h.o.s.slots[2]->backing;
    auto e=h.progress(&c);
    CHECK(e.status==OSC_BRIDGE_STOPPED && !e.observedPrefix && !h.o.certified);
    --h.o.s.slots[2]->backing;
    h.stale(c);
    CHECK(!h.clear() && !h.gate.settle());
}

void ownerGone() {
    std::unique_ptr<View> view;
    {
        Client h;
        auto t=h.begin(0);
        std::unique_ptr<OscProjectPrefix> m(h.create(t));
        CHECK(m);
        view=std::make_unique<View>(*m);
        CHECK(osc_live_abort(&h.gate,t));
        CHECK(h.progress().status==OSC_BRIDGE_POLL);
        CHECK(osc_prefix_bridge_stop(&h.o,&h.gate));
    }
    view->ml();
    view->gpu();
    view.reset();
}

void refusedSettlement() {
    for (bool nested:{false,true}) {
        Client h(K);
        auto t=h.begin(0);
        std::unique_ptr<OscProjectPrefix> m(h.create(t));
        CHECK(m);
        if (nested) {
            h.r.pause();
            auto child=h.begin(2);
            h.r.publish(child,h.o.incoming(2),7);
            h.o.s.paused.reset();
        }
        CHECK(osc_live_abort(&h.gate,t));
        m.reset();
        const auto pending=h.progress();
        if (nested) {
            // A committed child and aborted outer flight cannot be treated
            // as an isolated unpublished CREATE.
            CHECK(pending.status==OSC_BRIDGE_STOPPED && !pending.observedPrefix);
            CHECK(h.gate.pending().pendingBytes==33792*K);
        } else {
            CHECK(pending.status==OSC_BRIDGE_POLL);
            const auto proof=h.progress(&pending.cursor);
            CHECK(proof.observedPrefix==30720*K && proof.status==OSC_BRIDGE_PROOF);
            CHECK(osc_prefix_bridge_stop(&h.o,&h.gate));
            h.stale(proof.cursor); // stop between take and independent Ack
            CHECK(h.gate.pending().pendingBytes==33280*K);
        }
        CHECK(!h.clear() && !h.gate.settle() && !h.o.acknowledgements);
    }
}
}

int main() {
    shared(G); shared(K); scopes(); faults(); denied(); drift(); ownerGone(); refusedSettlement();
    CHECK(livePages.empty() && mapped==unmapped && mapped==15);
    std::cout<<"checks="<<count<<" scaled_unmaps="<<unmapped
             <<" layouts=2 authorizes=0 device=0 release=0\n";
}
