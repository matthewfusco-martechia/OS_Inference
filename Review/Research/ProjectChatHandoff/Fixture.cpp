// Compile only the generated guards, dynamic loop, selected bridge functions
// and this inert backend. Synthetic addresses are never dereferenced.
#include "Backend.hpp"
#include "DynamicDecode.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#undef assert
#define assert(test) do {if (!(test)) { std::cerr << "test failed at " << __LINE__ << '\n'; std::exit(1); }} while(false)
using namespace oscilla;

struct OscModel {
    struct { OscConfig config{5120,17408,40,40,8,151936,131072,0,0,false,4}; } weights;
    std::unique_ptr<Backend> gpu;
    std::vector<uint32_t> prefix;
    bool projectPrepared = true, projectDecoding = false, dynamicSession = false;
};
OscConfig osc_config(const OscModel *m) { return m->weights.config; }
std::string lastError;
void oscilla::setProjectError(const std::exception& e) { lastError=e.what(); }
#include "Bridge.inl"

namespace {
int live = 0;
struct View {
    OscProjectView backing;
    explicit View(OscProjectView plane) : backing(plane) { ++live; }
    ~View() { --live; }
};
using Buffer = std::shared_ptr<View>;
using Holder = bindings::Public<Buffer>;
using List = std::vector<Buffer>;
OscProjectView readView(const Buffer& b) { return b->backing; }

template<class F> void reject(F f) {
    try { f(); } catch (const std::logic_error&) { return; }
    assert(false && "accepted unsafe handoff");
}
void init(OscProjectPrefix& p, OscModel& m, unsigned n) {
    p.owner = &m; p.sealed = true; p.scope = "grant";
    p.width = n == 8192 ? 2048 : 2044;
    p.capacity = n == 8192 ? 6144 : 30720;
    p.loaded = n == 8192 ? 120 : 600;
    p.tokens.assign(p.complete(),7);
    uintptr_t at = 0x100000000ull;
    p.base = reinterpret_cast<unsigned char *>(at);
    for (size_t i=0;i<p.views.size();++i) {
        p.views[i] = {reinterpret_cast<void*>(at),p.capacity*8*rowBytes(i)};
        at += p.views[i].bytes;
    }
    p.bytes = p.capacity*46080ull;
}
void misuse() {
    OscModel m;
    OscProjectPrefix p;
    init(p,m,8192);
    List active;
    const bindings::Key k{&active,&m,&p,&m.prefix,p.views.data(),8192,6144,6144};
    auto fill = [&] {
        assert(active.empty() && !live);
        for (const auto& v : p.views) active.emplace_back(std::make_shared<View>(v));
    };
    fill();
    reject([&]{ Holder::detach(k,active,false,readView); });
    assert(active.size()==240 && live==240);
    active.clear();
    for (int fault=0;fault<=10;++fault) {
        fill();
        auto last = active.back().get();
        auto token=Holder::detach(k,active,true,readView);
        auto key=k;
        assert(live==240 && active.empty());
        List different;
        bool idle=true;
        switch (fault) {
        case 0:key.backend=&p;break;
        case 1:key.model=&p;break;
        case 2:key.bridge=&m;break;
        case 3:key.call=&m;break;
        case 4:++key.pitch;break;
        case 5:--key.rows;break;
        case 6:last->backing.data=nullptr;break;
        case 7:--last->backing.bytes;break;
        case 8:idle=false;break;
        case 9:active.emplace_back(std::make_shared<View>(p.views[0]));break;
        default:break;
        }
        auto& slot=fault==10 ? different : active;
        reject([&]{ Holder::attach(std::move(token),key,slot,idle,readView); });
        assert(!token && live==(fault==9 ? 1 : 0));
        active.clear();
        reject([&]{ Holder::attach(std::move(token),k,active,true,readView); });
    }
    fill();
    auto once=Holder::detach(k,active,true,readView);
    Holder::attach(std::move(once),k,active,true,readView);
    assert(live==240 && active.size()==240);
    active.clear();
    reject([&]{ Holder::attach(std::move(once),k,active,true,readView); });
}

enum Fault { ok, aborted, childLost, stale, owner, revoked, swapped, alias, anotherCall,
             remap, truncated, otherSuffix, shortSuffix, badCount, changedPrompt,
             busy, errorWait, errorFinish, errorRebind, errorAfter, stop };
struct Fake final : Backend {
    List bound;
    bool active=false;
    unsigned trigger=8, submitted=0, waited=0, seed=0, wraps=0;
    bool pending=false, resumed=false;
    Fault fault=ok;
    std::array<unsigned,3> output{};
    std::vector<unsigned> positions;

    void prepareProject() override {}
    void setYarn(const float*) override {}
    size_t begin(const OscBuffer*,uint32_t,uint32_t anchor,bool packed,const ProjectKV* p,
               const bindings::Key* restore,bindings::Ticket ticket) override {
        assert(packed && !active && bound.empty() && waited==submitted);
        if (!p || !p->length) {
            assert(!restore && !ticket);
            active=true;
            seed=anchor;
            return 0;
        }
        if (restore) {
            assert(ticket && resumed && live==240);
            Holder::attach(std::move(ticket),*restore,bound,true,readView);
            if (fault==errorRebind) throw std::runtime_error("resume failed");
        } else {
            for (size_t j=0;j<240;++j) {
                bound.emplace_back(std::make_shared<View>(p->planes[j]));
                ++wraps;
            }
        }
        assert(bound.size()==240 && live==240);
        seed=anchor;
        submitted=waited=0;
        active=true;
        return restore && fault!=badCount ? bound.size() : 0;
    }
    bindings::Ticket park(const bindings::Key& k) override {
        assert(active && !resumed && k.backend==static_cast<Backend*>(this));
        return Holder::detach(k,bound,submitted==waited && fault!=busy,readView);
    }
    void submit(uint32_t,uint32_t) override { assert(false); }
    bool submitGuarded(uint32_t pos,uint32_t step,dynamic::CommitGate *gate) override {
        assert(active && bound.size()==240 && step==submitted && gate);
        if (!resumed && trigger==gate->record.ordinal) pending=true;
        if (gate->discard(true,submitted==waited)) return false;
        positions.push_back(pos);
        seed+=1;
        output[step%3]=seed;
        ++submitted;
        return true;
    }
    uint32_t wait(uint32_t i) override {
        assert(active && i==waited && i<submitted);
        if (fault==errorWait) throw std::runtime_error("device failed");
        ++waited;
        return output[i%3];
    }
    void finish() override {
        bound.clear();
        active=false;
        seed=0;
        waited=submitted;
        if (fault==errorFinish) throw std::runtime_error("finish failed");
    }
};

struct Trial {
    OscModel model;
    OscProjectPrefix p;
    Fake *gpu;
    std::array<OscBuffer,240> suffix{};
    OscDynamicContext t{};
    std::array<OscVetoStep,256> steps{};
    std::vector<uint32_t> ids,input;
    unsigned calls=0;

    Trial(unsigned n,bool keep,Fault fault,unsigned signal) : input(n,7) {
        init(p,model,n);
        gpu=new Fake();
        model.gpu.reset(gpu);
        gpu->trigger=signal;
        gpu->fault=fault;
        t.receiver=this;
        t.depth=t.recheck=1;
        t.suspend_public=keep;
        t.capacity=256;
        t.attempts=steps.data();
        t.uptime_ns=[](){static uint64_t tick=0;return ++tick;};
        uintptr_t address=0x300000000ull;
        for (size_t i=0;i<suffix.size();++i) {
            suffix[i]={reinterpret_cast<void*>(address),8*2560*rowBytes(i)};
            address+=suffix[i].bytes;
        }
    }
    bool after(uint32_t requested,uint32_t delivered,bool resume) {
        ++calls;
        assert(model.dynamicSession && !model.projectDecoding && !gpu->active && gpu->bound.empty());
        assert(ids.size()==delivered && resume==bool(requested));
        if (!resume) return true;
        assert(requested==delivered && live==(t.suspend_public && requested>1 ? 240 : 0));
        // No token or references from the old segment are accessible here.
        // Simulate independent foreground use of the now empty backend.
        reject([&]{ dynamic::Guard nested(model.dynamicSession); });
        assert(model.dynamicSession);
        const auto survivors=live;
        {
            dynamic::Guard foreground(model.projectDecoding);
            Backend& lane=*gpu;
            assert(lane.begin(nullptr,512,9999,true,nullptr)==0);
            assert(gpu->bound.empty() && live==survivors);
            bool lost=false;
            try {
                gpu->output.fill(9999);
                if (gpu->fault==childLost) throw std::runtime_error("isolated child fault");
                lane.finish();
            } catch (const std::runtime_error&) {
                lane.finish();
                lost=true;
            }
            assert(lost==(gpu->fault==childLost));
            assert(!gpu->active && gpu->bound.empty() && live==survivors);
        }
        gpu->resumed=true;
        switch(gpu->fault) {
        case aborted:return false; // revoked parent or cancelled completion
        case stale:p.scope="different"; break;
        case owner:p.owner=nullptr;break;
        case revoked:p.sealed=false;break;
        case swapped:p.views[88].data=p.views[89].data;break;
        case alias:suffix[9].data=p.base;break;
        case remap:p.base=nullptr;break;
        case truncated:--p.bytes;break;
        case otherSuffix:suffix[3].data=suffix[6].data;break;
        case shortSuffix:--suffix[7].bytes;break;
        case changedPrompt:++input[17];break;
        case anotherCall:t.receiver=&input;break;
        case errorAfter:throw std::runtime_error("foreground fault");
        default:break;
        }
        return true; // including isolated child loss
    }
    void run(unsigned limit,bool success) {
        lastError.clear();
        const unsigned pitch=(input.size()-p.complete()+limit+511)/512*512;
        for(size_t i=0;i<suffix.size();++i) suffix[i].bytes=8*pitch*rowBytes(i);
        auto result=osc_probe_dynamic_project(&model,&p,"grant",p.complete(),p.width,uint32_t(p.complete()),
            input.data(),input.size(),suffix.data(),suffix.size(),pitch,17,limit,
            [](void* x,uint32_t id) {
                auto& s=*static_cast<Trial*>(x);
                assert(id==17+s.ids.size());
                s.ids.push_back(id);
                return s.gpu->fault!=stop || s.ids.size()<4;
            },&t,[](void* x,uint32_t ordinal) {
                auto& s=*static_cast<Trial*>(x);
                assert(s.ids.size()==ordinal);
                return s.gpu->pending || (ordinal==s.gpu->trigger && ordinal==1);
            },[](void* x,uint32_t r,uint32_t e,bool resume) {
                return static_cast<Trial*>(x)->after(r,e,resume);
            });
        if (result!=success) std::cerr << input.size() << ' ' << limit << ' ' << t.suspend_public
            << ' ' << gpu->trigger << ' ' << gpu->fault << ' ' << lastError << '\n';
        assert(result==success && !model.dynamicSession && !model.projectDecoding);
        assert(!live && !gpu->active && gpu->bound.empty() && gpu->waited==gpu->submitted);
        if (!success) {
            assert(gpu->positions.size()<=gpu->trigger-1 && t.restored_planes==0);
            return;
        }
        const bool early=gpu->fault==stop;
        const bool handoff=!early && gpu->trigger>1 && gpu->trigger<limit;
        assert(ids.size()==(early ? 4 : limit) && calls==1);
        assert(bool(t.release_start_ns)==handoff);
        const unsigned held=handoff && t.suspend_public ? 240 : 0;
        assert(t.saved_planes==held && t.restored_planes==held);
        if (handoff) {
            assert(t.release_start_ns<t.release_end_ns && t.release_end_ns<t.rebind_start_ns &&
                   t.rebind_start_ns<t.rebind_end_ns);
            assert(gpu->wraps==(held ? 240 : 480));
        }
        for (size_t i=0;i<gpu->positions.size();++i) assert(gpu->positions[i]==input.size()+i);
    }
};
}

int main() {
    misuse();
    for (unsigned n : {8192u,32704u}) {
        for (bool keep : {false,true}) {
            for (unsigned signal : {1u,8u,16u,300u})
                for (unsigned limit : {1u,8u,64u,256u}) Trial(n,keep,ok,signal).run(limit,true);
            Trial(n,keep,stop,8).run(64,true);
            Trial(n,keep,childLost,8).run(64,true);
            Trial(n,keep,aborted,8).run(64,false);
        }
        for (Fault f : {stale,owner,revoked,swapped,alias,anotherCall,remap,truncated,otherSuffix,shortSuffix,
                        badCount,changedPrompt,busy,errorWait,errorFinish,errorRebind,errorAfter})
            Trial(n,true,f,8).run(64,false);
    }
    std::cout<<"PASS 110 dynamic trials plus one-use binding checks\n";
}
