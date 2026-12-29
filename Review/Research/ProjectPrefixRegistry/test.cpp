#include "PrefixRegistry.h"
#include <atomic>
#include <functional>
#include <thread>
#include <type_traits>
#include <sys/mman.h>
#include <unistd.h>
#include "GateFixture.inc"

namespace {
namespace p=osc::research::prefix;
using State=p::State;
using Notice=p::SettlementSource::Notice;
static_assert(!std::is_copy_constructible_v<Notice>);
static_assert(!std::is_constructible_v<Notice,const p::SettlementSource&,
              const Identity&,const Settlement&>);
void *page=nullptr;
uint64_t length=0;
unsigned unmaps=0;
}
extern "C" int release_fixture_page(void *ptr,size_t bytes) {
    if (!page || ptr!=page || bytes!=length) std::abort();
    ++unmaps;
    page=nullptr;
    return ::munmap(ptr,getpagesize());
}

namespace {
// Exercise the actual watch and callbacks with a scaled backing. No MLX,
// model, production engine, or device-specific runtime.
struct Map {
    std::unique_ptr<osc::drain::Owner> owner;
    std::shared_ptr<OscPrefixBorrow> view;
    explicit Map(const p::Registration& reg) {
        CHECK(!page && reg.witness);
        owner=std::make_unique<osc::drain::Owner>(reg.witness.get(),reg.key);
        length=reg.key.bytes;
        owner->plan(length);
        page=::mmap(nullptr,getpagesize(),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        CHECK(page!=MAP_FAILED);
        owner->mapped(page);
        view={owner->borrow(false,page,16),osc_prefix_dispose};
        CHECK(view);
    }
    void release(bool success=true) {
        owner.reset();
        osc_prefix_wrapped(view.get(),success);
        if (success) osc_prefix_return_mlx(view.get());
        view.reset();
    }
};

struct Host {
    Reader reader;
    Owner& o;
    OscLiveGate& gate;
    p::Registry registry;
    const Identity id;
    const uint64_t row;
    p::Registration reg;
    p::Window window{};
    explicit Host(uint64_t row=K,uint64_t ceiling=limit)
        :reader(row,ceiling),o(reader.owner),gate(reader.gate),registry(o,gate,o.s),
         id(o.s.current),row(row) {}

    OscLiveTicket begin(unsigned i) {
        OscLiveTicket t{};
        CHECK(reader.begin(o.incoming(i),t)==OSC_LIVE_BEGIN);
        return t;
    }
    OscLiveTicket create(unsigned i=0) {
        const auto a=begin(i);
        auto stale=o.s;
        ++stale.current.generation;
        CHECK(!registry.open(stale).witness);
        stale=o.s; ++stale.ledger;
        CHECK(!registry.open(stale).witness);
        stale=o.s; stale.layout.page=4096;
        CHECK(!registry.open(stale).witness);
        stale=o.s; ++stale.owners[0];
        CHECK(!registry.open(stale).witness);
        reg=registry.open(o.s);
        CHECK(reg.witness && reg.key.serial==a.serial && reg.key.prefix==a.prefix);
        CHECK(reg.key.bytes==30720*row && !registry.open(o.s).witness);
        return a;
    }
    void share(OscLiveTicket a,unsigned i,bool interrupt) {
        if (interrupt) {
            reader.pause();
            auto t=begin(2);
            reader.publish(t,o.incoming(2),7);
            o.s.paused.reset();
        }
        reader.publish(a,o.incoming(i),28);
        CHECK(registry.present()); // owner settled A, including any completed child
        auto b=begin(1-i);
        reader.publish(b,o.incoming(1-i),18);
        CHECK(!gate.settle() && registry.present());
    }
    void offer(bool valid=true) {
        o.inspectClose=[&](const Notice& n) {
            CHECK(!registry.close(n,n.change.ledger+1).transition);
            window=registry.close(n,o.s.ledger);
            CHECK(bool(window.transition)==valid);
            CHECK(!registry.close(n,n.change.ledger).transition);
        };
        CHECK(!registry.present()); // observer supplied NO ack
        o.inspectClose={};
    }
    void release(uint32_t mask=11) {
        CHECK(!gate.detach(o.held,OSC_LIVE_PREFIX));
        CHECK(gate.detach(o.held,mask));
        o.held=gate.pending().after;
        o.update();
        offer();
        CHECK(window.transition==gate.pending().serial);
    }
    p::Result take() { return registry.collect(id,o.s.ledger,window); }
    p::Fallback fallback() { return registry.fallback(id,o.s.ledger,window); }
};

void repeated(uint64_t row) {
    Host h(row);
    auto& g=h.gate;
    p::Window prior{};
    for (unsigned i=0;i<2;++i) {
        auto a=h.create(i);
        Map m(h.reg);
        h.share(a,i,!i);
        if (prior.transition) {
            CHECK(h.registry.collect(h.id,prior.ledger,prior).state==State::Invalid);
            CHECK(h.registry.cancel(h.id,prior.key)==State::Invalid);
        }
        auto replace=h.begin(i);
        h.reader.publish(replace,h.o.incoming(i),11);
        CHECK(g.pending().pendingBytes==2560*row);
        CHECK(h.registry.present()); // independent test host attests prior replacement
        h.release(i?15:11);
        prior=h.window;
        CHECK(h.take().state==State::Waiting);
        auto s=h.fallback();
        CHECK(s.status==Status::KVShort && s.budget.held_bytes==36352*row);
        CHECK(s.budget.required_bytes==71680*row && s.input.chat_reserve_bytes==2560*row);
        CHECK(h.take().pendingKV==(35840+512*i)*row);
        auto w=h.window; ++w.key.serial;
        CHECK(h.registry.collect(h.id,w.ledger,w).state==State::Invalid);
        w=h.window; ++w.transition;
        CHECK(h.registry.collect(h.id,w.ledger,w).state==State::Invalid);
        auto other=h.id; ++other.scope;
        CHECK(h.registry.collect(other,h.window.ledger,h.window).state==State::Invalid);
        other=h.id; ++other.binary;
        CHECK(h.registry.fallback(other,h.window.ledger,h.window).status==Status::Invalid);
        CHECK(h.registry.cancel(other,h.reg.key)==State::Invalid);
        CHECK(h.registry.collect(h.id,h.window.ledger-1,h.window).state==State::Invalid);
        m.owner.reset();
        CHECK(h.take().state==State::Waiting);
        m.release();
        auto ok=h.take();
        CHECK(ok.state==State::Retired && ok.retiredPrefix==30720*row);
        CHECK(ok.pendingKV==(5120+512*i)*row && ok.attachedKV==512*(1-i)*row);
        CHECK(h.take().state==State::Duplicate && !h.take().retiredPrefix);
        auto f=h.fallback();
        CHECK(f.status==Status::Unknown && f.budget.held_bytes==5632*row);
        CHECK(f.budget.required_bytes==40960*row && f.budget.required_bytes+ok.retiredPrefix==
              s.budget.required_bytes);
        CHECK(!f.input.shared_rows && !f.input.candidate_rows && f.input.work==OSC_KV_RUN);
        CHECK(g.pending().serial==h.window.transition && g.pending().pendingBytes==
              ok.pendingKV+ok.retiredPrefix);
        h.o.stuck=true;
        CHECK(!h.registry.present()); // no retirement of private KV or scratch inferred
        OscLiveTicket denied{};
        CHECK(h.reader.begin(h.o.incoming(i),denied)==OSC_LIVE_DEFER && !denied.serial);
        h.o.stuck=false;
        CHECK(h.registry.present()); // external simulated settlement only
        ++h.o.revision;
    }
}

void race(bool cancel) {
    Host h;
    auto a=h.create();
    Map m(h.reg);
    CHECK(h.gate.abort(a));
    h.offer();
    m.release();
    p::Result results[8]{};
    State cancelled=State::Invalid;
    std::array<std::thread,8> workers;
    std::atomic<bool> ready{false};
    for (size_t j=0;j<workers.size();++j) {
        workers[j]=std::thread([&,j] {
            while (!ready.load()) std::this_thread::yield();
            if (cancel && !j) cancelled=h.registry.cancel(h.id,h.reg.key);
            else results[j]=h.take();
        });
    }
    ready=true;
    for (auto& t:workers) t.join();
    uint64_t total=0;
    unsigned winners=0;
    for (const auto& r:results) {
        total+=r.retiredPrefix;
        winners+=r.state==State::Retired;
    }
    CHECK(winners<=1 && total==winners*30720*K);
    if (winners) {
        CHECK(h.take().state==State::Duplicate && h.take().pendingKV==2560*K);
        CHECK(!cancel || cancelled==State::Duplicate);
    } else {
        CHECK(cancel && cancelled==State::Quarantined && h.take().pendingKV==33280*K);
        CHECK(h.take().state==State::Quarantined);
    }
}

void ownerBoundaries() {
    Host h;
    p::Registry duplicate(h.o,h.gate,h.o.s);
    const auto a=h.create();
    CHECK(!duplicate.open(h.o.s).witness);
    Map m(h.reg);
    bool callback=false;
    h.o.inspectClose=[&](const Notice&) { callback=true; };
    const auto direct=[&]() {
        return static_cast<Authority&>(h.o).settle(h.id,h.gate.pending());
    };
    CHECK(!direct().serial && !callback);
    CHECK(!h.gate.settle() && !h.registry.present() && !callback);
    CHECK(!duplicate.present());
    h.o.inspectClose={};
    Host other;
    auto b=other.create();
    CHECK(other.gate.abort(b));
    other.o.inspectClose=[&](const Notice& n) {
        // Even equal fixture identity numbers cannot substitute another gate.
        CHECK(!h.registry.close(n,other.o.s.ledger).transition);
    };
    CHECK(!other.registry.present());
    other.o.inspectClose={};
    CHECK(h.gate.abort(a) && !h.registry.open(h.o.s).witness);
    // Even after abort, neither direct call can construct an owner notice.
    // A genuine notice is single-frame, nonrecursive and thread confined.
    h.o.inspectClose=[&](const Notice& n) {
        CHECK(!callback);
        callback=true;
        CHECK(!direct().serial && !h.registry.present());
        bool blocked=false;
        std::thread outsider([&] {
            blocked=!direct().serial && !h.registry.close(n,n.change.ledger).transition;
        });
        outsider.join();
        CHECK(blocked);
        h.window=h.registry.close(n,n.change.ledger);
        CHECK(h.window.transition==n.change.serial);
    };
    const auto& pending=h.gate.pending();
    h.o.overrideAck={h.id.reader,h.id.generation,pending.serial,pending.ledger+1,pending.pendingBytes};
    CHECK(!direct().serial && !h.gate.settle() && !callback);
    CHECK(!h.registry.present() && callback);
    h.o.inspectClose={};
    CHECK(!h.registry.present()); // a well-shaped external Ack cannot settle a waiting watch
    CHECK(!h.o.acknowledgements && h.o.s.ledger==pending.ledger);
    m.release();
    CHECK(h.take().state==State::Retired);
    CHECK(h.registry.present());
    CHECK(h.registry.cancel(h.id,h.reg.key)==State::Duplicate);
    Host missed;
    auto t=missed.begin(0);
    missed.o.inactive=true;
    CHECK(!missed.registry.open(missed.o.s).witness);
    missed.o.inactive=false;
    CHECK(!missed.registry.open(missed.o.s).witness && missed.gate.abort(t));
    CHECK(!missed.registry.open(missed.o.s).witness); // cannot register from abort
    Host stopped;
    const auto r=stopped.create();
    CHECK(stopped.registry.cancel(stopped.id,stopped.reg.key)==State::Quarantined);
    CHECK(stopped.gate.abort(r));
    stopped.offer(false);
    CHECK(stopped.fallback().status==Status::Invalid);
}

void failures() {
    for (int fault=0;fault<4;++fault) {
        Host h;
        auto a=h.create();
        Map m(h.reg);
        h.gate.revoke();
        CHECK(h.gate.abort(a));
        h.offer();
        CHECK(h.take().state==State::Waiting);
        if (!fault) {
            CHECK(h.registry.cancel(h.id,h.reg.key)==State::Quarantined);
        }
        if (fault==3) {
            m.owner.reset();
            CHECK(h.take().state==State::Waiting && h.take().pendingKV==33280*K);
            CHECK(h.registry.cancel(h.id,h.reg.key)==State::Quarantined);
        }
        m.release(fault!=1);
        if (fault==2) {
            OscPrefixRecord r{};
            CHECK(osc_prefix_take(h.reg.witness.get(),h.reg.key,&r)==OSC_PREFIX_RELEASED);
        }
        CHECK(h.take().state==State::Quarantined);
        CHECK(!h.take().retiredPrefix && h.take().pendingKV==33280*K);
        CHECK(!h.registry.present());
        CHECK(!h.o.acknowledgements && h.o.s.ledger==h.window.ledger);
        auto q=h.fallback();
        CHECK(q.status==Status::KVShort && q.budget.held_bytes==33280*K);
    }
    Host h;
    auto a=h.create();
    Map m(h.reg);
    h.share(a,0,true);
    const auto replace=h.begin(0);
    h.reader.publish(replace,h.o.incoming(0),14);
    CHECK(h.gate.detach(h.o.held,11));
    h.offer(false); // avoid mixing a prior unsettled private replacement
    CHECK(h.take().state==State::Invalid && !h.window.transition);
    CHECK(h.registry.cancel(h.id,h.reg.key)==State::Quarantined);
    m.release();
}

void limitCase(bool below) {
    Host h(K,40960*K-below);
    auto a=h.create();
    Map m(h.reg);
    h.share(a,0,true);
    h.release();
    m.release();
    CHECK(h.take().state==State::Retired);
    CHECK(h.fallback().status==(below?Status::KVShort:Status::Unknown));
}
} // namespace

int main() {
    repeated(G);
    repeated(K);
    race(false);
    race(true);
    ownerBoundaries();
    failures();
    limitCase(false);
    limitCase(true);
    CHECK(!page && unmaps==14);
    std::cout<<"checks="<<count<<" fixture_unmaps="<<unmaps
             <<" g64_before="<<71680*G<<" g64_after="<<40960*G
             <<" k32_before="<<71680*K<<" k32_after="<<40960*K
             <<" authorizes=0\n";
}
