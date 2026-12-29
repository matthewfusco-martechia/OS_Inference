// Model-free host. Only the content and command transport are artificial.
// Native guards, attempt bookkeeping, engine functions and callbacks are compiled as staged.
#include "abi.h"
#include "Backend.hpp"
#include "DynamicDecode.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

using namespace oscilla;
using Byte=unsigned char;
using U=uint32_t;
Mapping::~Mapping() = default; // No mapping is opened by this host.
#include "engine.inc"

static constexpr U N=32704, Prefix=30660, Tail=2560, Head=10240, Layers=40, Planes=6*Layers;
static unsigned cases=0, checks=0;
#define ASSERT(x) do { if (!(x)) { std::fprintf(stderr,"case %u failed at %d: %s\n", cases, __LINE__, #x); std::abort(); } } while (false)
enum class Fault { none, cancelOuter, revoke, deny, cancelChild, throwAfter, childError, duplicate,
    aliasTail, aliasPublic, aliasScratch, aliasSelf, wrongLength, wrongPrefix, wrongOwner,
    wrongSeed, wrongPitch, staleTail, stalePublic, staleScratch, corrupt, busy, failedPart,
    wrongCurrentSeed, nonshared };
struct Job {
    U mode, at, cut; // whole, replay or retain. Trigger on prediction seed ordinal "at".
    bool before;
    Fault fault;
    U plane, head;
};

static U stride(U plane) { return plane%3 ? 4 : 64; }
struct Storage {
    // Only the private stripes touched by the fake writer are materialized.
    std::unique_ptr<Byte[]> region{new Byte[46080*Tail]};
    OscBuffer tail[Planes]{}, chat[Planes]{};
    OscProjectView shared[Planes]{};
    std::array<Byte,Head> a{},b{};
    Storage() {
        size_t n=0;
        for (U i=0;i<Planes;++i) {
            const size_t w=8*stride(i);
            tail[i]={region.get()+n*Tail,w*Tail};
            // These private and public address ranges are used solely for
            // disjointness and length checks. There is no dereference.
            shared[i]={reinterpret_cast<void*>((uintptr_t(1)<<38)+n*30720),w*30720};
            chat[i]={reinterpret_cast<void*>((uintptr_t(1)<<39)+n*512),w*512};
            n+=w;
        }
        ASSERT(n==46080);
    }
    Byte *address(U j,U h,U offset) {
        ASSERT(j<Planes && h<8 && offset<Tail);
        return static_cast<Byte*>(tail[j].data)+(h*Tail+offset)*stride(j);
    }
};

// Shared-memory properties used by the unmodified binding lambda.
enum Status { MTLCommandBufferStatusNotEnqueued, InFlight, MTLCommandBufferStatusCompleted };
enum { MTLStorageModeShared=1 };
struct Command {
    Status status=MTLCommandBufferStatusNotEnqueued;
    bool error=false;
    explicit operator bool() const { return true; }
};
struct Buffer {
    void *contents;
    size_t length;
    int storageMode=MTLStorageModeShared;
    explicit operator bool() const { return contents!=nullptr; }
};

struct Fake final: Backend {
    Storage& mem;
    Job job;
    OscConfig c{};
    struct Params { U capacity,prefix,pitch; } params{};
    std::vector<Buffer> cache,projectCache;
    U seed[3]{},result[3]{};
    Buffer tokens{seed,sizeof seed},x,xn;
    bool commands[3]{}, privateChild=false, active=false;
    U visits[64][Layers]{}, nextBegin=0, finishes=0, outerBegins=0;
    U unobserved=0, partials=0;
    Fake(Storage& m,Job j):mem(m),job(j),x{m.a.data(),Head},xn{m.b.data(),Head} {
        c.layers=Layers; c.kv_heads=8; c.hidden=5120; c.context=131072; c.vocab=151936;
    }
    void setYarn(const float *) override { ASSERT(false); }
    void prepareProject() override { ASSERT(false); }
    void begin(const OscBuffer *kv,U pitch,U first,bool packed,const ProjectKV *project) override {
        ASSERT(project && packed && !active && cache.empty() && projectCache.empty());
        ++nextBegin; active=true;
        privateChild=!project->length;
        params={pitch,project->length,project->capacity};
        for (U j=0;j<Planes;++j) {
            cache.push_back({kv[j].data,kv[j].bytes});
            if (project->planes) {
                const auto& v=project->planes[j];
                projectCache.push_back({const_cast<void *>(v.data),v.bytes});
            }
        }
        seed[0]=first;
        if (!privateChild && ++outerBegins==2) {
            if (job.fault==Fault::wrongSeed) ++seed[0];
            if (job.fault==Fault::staleTail) std::swap(cache[0],cache[3]);
            if (job.fault==Fault::stalePublic) std::swap(projectCache[0],projectCache[3]);
            if (job.fault==Fault::staleScratch) std::swap(x,xn);
            if (job.fault==Fault::wrongPitch) --params.pitch;
        }
        if (privateChild) { mem.a.fill(7); mem.b.fill(243); }
    }
    void finish() override {
        for (auto& b:commands) { unobserved+=b; b=false; }
        cache.clear(); projectCache.clear();
        active=false; ++finishes;
    }
    U wait(U step) override {
        const auto i=step%3;
        ASSERT(active && commands[i]);
        commands[i]=false;
        return result[i];
    }
    void submit(U position,U step) override { ASSERT(submitGuarded(position,step,nullptr)); }

    // A fully encoded, abandoned group has no math or append effects. Perform
    // the synthetic work only at a commit. Both vectors affect every layer.
    void work(U token,U position,U from,U until) {
        ASSERT(!privateChild && position>=N && position<N+63 && from<until && until<=40);
        if (!from) for (U i=0;i<Head;++i) {
            mem.a[i]=Byte(token+position+i);
            mem.b[i]=Byte(7*token+2*position+i);
        }
        for (U l=from;l<until;++l) {
            ++visits[position-N][l];
            for (U j=6*l;j<6*l+6;++j) for (U h=0;h<8;++h) {
                auto *cell=mem.address(j,h,position-Prefix);
                for (U z=0;z<stride(j);++z)
                    cell[z]=Byte(mem.a[(37*j+z)%Head]+mem.b[(41*h+z)%Head]+h+j);
            }
            for (U i=0;i<Head;++i) { mem.a[i]+=3; mem.b[i]+=5; }
        }
    }
    bool submitGuarded(U position,U step,dynamic::CommitGate *check) override {
        const unsigned d=5120,s=step%3;
        ASSERT(active && !commands[s] && (privateChild==!check));
        bool packedCache=true, enc=true;
        auto *p=&params;
        Command cb;
#include "initial.inc"
        U from=lower;
        const auto token=seed[s];
        auto drainPart=[&](U until) {
            ASSERT(cb.status==InFlight && !privateChild);
            work(token,position,from,until);
            from=until;
            ++partials;
            cb.status=MTLCommandBufferStatusCompleted;
            if (position+1==N+job.at && until==job.cut) {
                switch (job.fault) {
                    case Fault::failedPart: cb.error=true; break;
                    case Fault::busy: commands[0]=true; break;
                    case Fault::wrongCurrentSeed: ++seed[s]; break;
                    case Fault::nonshared: cache[0].storageMode=0; break;
                    default: break;
                }
            }
        };
        for (unsigned i=lower;i<c.layers;++i) {
            const bool last=i+1==c.layers;
#include "loop.inc"
        }
#include "final.inc"
        if (!privateChild) {
            work(token,position,from,Layers);
            result[s]=U(mem.a[41])+256u*mem.b[8001];
        } else {
            if (job.fault==Fault::childError) throw std::runtime_error("synthetic child failure");
            mem.a.fill(Byte(91+step)); mem.b.fill(Byte(72+step));
            result[s]=token+1;
        }
        commands[s]=true;
        seed[(s+1)%3]=result[s];
        return true;
    }
};

// Closed form independent of Fake::work, its addressing helper, layer
// iteration and ring. Verify every active byte of every emitted draft row.
static U expected(Storage& m,U token,U ordinal) {
    const U pos=32703+ordinal;
    size_t offset=0;
    for (U plane=0;plane<240;++plane) {
        U k=plane/6, width=(plane%6==0 || plane%6==3)?64:4;
        for (U head=0;head<8;++head) {
            const auto *cell=m.region.get()+offset+(2043+ordinal)*width;
            for (U z=0;z<width;++z) {
                const auto lo=token+pos+((37*plane+z)%10240)+3*k;
                const auto hi=7*token+2*pos+41*head+z+5*k;
                ASSERT(cell[z]==Byte(lo+hi+head+plane));
            }
            offset+=2560*width;
        }
    }
    ASSERT(offset==117964800);
    return Byte(token+pos+161) + (U(Byte(7*token+2*pos+8201))<<8);
}

struct Session {
    Job j;
    Storage& mem;
    OscModel model{};
    Fake *gpu;
    OscDynamicContext trace{};
    OscVetoStep steps[64]{};
    U prompt[N]{},privatePrompt[160]{};
    U stop, polls=0, handoffs=0;
    bool published=false, declined=false, inChild=false;
    std::vector<U> out, foreground;
    Session(Job job, Storage& bank):j(job), mem(bank), stop(std::min(64u,j.at+3)) {
        ++cases;
        model.gpu=std::make_unique<Fake>(mem,j);
        gpu=static_cast<Fake*>(model.gpu.get());
        model.weights.config=gpu->c;
        model.projectPrepared=true;
        init_trace(&trace,steps,this,j.mode);
    }
    static bool emit(void *ctx,U id) {
        auto& s=*static_cast<Session*>(ctx);
        ASSERT(s.model.projectDecoding && s.model.dynamicSession);
        if (s.inChild) {
            s.foreground.push_back(id);
            ASSERT(id==700+s.foreground.size());
            return s.foreground.size()<(s.j.fault==Fault::cancelChild ? 4u : 7u);
        }
        ASSERT(!s.model.paused);
        s.out.push_back(id);
        return s.out.size()<s.stop;
    }
    static bool pending(void *ctx,U k) {
        auto& s=*static_cast<Session*>(ctx);
        ASSERT(k==s.out.size() && s.model.projectDecoding && !s.inChild);
        if (k!=s.j.at) return k>s.j.at;
        const U hit=1+2*(s.j.cut/10)+U(s.j.before);
        return ++s.polls==hit;
    }
    static bool drained(void *ctx,U request,U delivered,bool resume) {
        auto& s=*static_cast<Session*>(ctx);
        ASSERT(s.model.dynamicSession && !s.model.projectDecoding && !s.gpu->active);
        ASSERT(!s.handoffs++ && request==delivered && delivered==s.out.size() && resume);
        ASSERT(delivered==s.j.at+(s.j.mode==0 || s.j.cut==40 ? 1u : 0u));
        const auto f=s.j.fault;
        const bool parked=s.j.mode==2 && s.j.cut>0 && s.j.cut<40;
        ASSERT(bool(s.model.paused)==parked);
        if (f==Fault::throwAfter) throw std::runtime_error("after-drain callback");
        if (f==Fault::cancelOuter) return false;
        if (f==Fault::deny) { s.declined=true; return true; }

        OscBuffer chat[Planes];
        std::copy_n(s.mem.chat,Planes,chat);
        ProjectKV privateOnly{};
        if (f==Fault::aliasTail) chat[2].data=s.mem.tail[239].data;
        if (f==Fault::aliasPublic) chat[1].data=const_cast<void*>(s.mem.shared[1].data);
        if (f==Fault::aliasScratch) chat[3].data=s.mem.a.data();
        if (f==Fault::aliasSelf) chat[3]=chat[0];
        if (f==Fault::wrongLength) --chat[21].bytes;
        if (f==Fault::wrongPrefix) privateOnly.planes=s.mem.shared;
        auto privateCall=[&] {
            s.inChild=true;
            bool ok=projectDecode(&s.model,privateOnly,s.privatePrompt,160,chat,240,512,
                                  701,64,emit,&s);
            s.inChild=false;
            ASSERT(!s.model.projectDecoding && !s.gpu->active);
            return ok;
        };
        // A false child result must poison the continuation even if a buggy
        // host then returns true. An ordinary cancelled child returns true
        // from the decoder but the host declines publication.
        if (!privateCall()) { s.declined=true; return true; }
        ASSERT(s.foreground.size()==(f==Fault::cancelChild ? 4u : 7u));
        s.published=f!=Fault::cancelChild;
        if (f==Fault::duplicate) {
            ASSERT(!privateCall() && s.foreground.size()==7);
            return true;
        }
        if (f==Fault::wrongOwner) s.trace.receiver=&s.model;
        if (f==Fault::corrupt)
            s.mem.address(s.j.plane,s.j.head,N+s.j.at-1-Prefix)[stride(s.j.plane)-1]^=1;
        if (f==Fault::revoke) return false;
        return true;
    }
    void run(bool success) {
        bool ok=dynamicDecode(&model,{mem.shared,30720,Prefix},prompt,N,mem.tail,240,Tail,19,64,
                              emit,&trace,pending,drained);
        ASSERT(ok==success && !gpu->active && !model.paused &&
               !model.projectDecoding && !model.dynamicSession);
        ASSERT(gpu->nextBegin==gpu->finishes);
        for (bool busy:gpu->commands) ASSERT(!busy);
        ASSERT(out.size()==(ok?stop:j.at) && out.front()==19);
        U expectedID=19;
        for (U k=1;k<out.size();++k) {
            expectedID=expected(mem,expectedID,k);
            ASSERT(out[k]==expectedID);
            for (U layer=0;layer<40;++layer)
                ASSERT(gpu->visits[k-1][layer]==1+U(j.mode==1 && k==j.at && layer<j.cut));
        }
        if (!ok) {
            // A rejected return is terminal, no failed prediction emitted or
            // retried. Only a complete prefix of the draft row was written.
            for (U layer=0;layer<40;++layer)
                ASSERT(gpu->visits[j.at-1][layer]==U(layer<j.cut));
            ASSERT(gpu->outerBegins<=2);
            if (j.fault==Fault::childError) ASSERT(foreground.size()==1 && !published);
            if (j.fault==Fault::duplicate || j.fault==Fault::revoke)
                ASSERT(foreground.size()==7 && published && gpu->outerBegins==1);
            if (j.fault==Fault::aliasTail || j.fault==Fault::aliasPublic ||
                j.fault==Fault::aliasScratch || j.fault==Fault::aliasSelf ||
                j.fault==Fault::wrongLength || j.fault==Fault::wrongPrefix ||
                j.fault==Fault::cancelOuter || j.fault==Fault::throwAfter)
                ASSERT(foreground.empty() && !published && gpu->outerBegins==1);
            return;
        }
        U saved=j.mode==2 && j.cut<40 ? j.cut : 0;
        ASSERT(check_trace(&trace,j.at,saved));
        ASSERT(handoffs==1 && gpu->outerBegins==2);
        if (saved) {
            ASSERT(steps[j.at-1].saved_layers==saved);
            auto& taken=steps[j.at];
            ASSERT(taken.restored_layers==saved && taken.private_entry==U(j.fault!=Fault::deny));
            taken.checked_bytes--;
            ASSERT(!check_trace(&trace,j.at,saved));
            taken.checked_bytes++;
        }
        ASSERT(published==(j.fault==Fault::none));
        ASSERT(declined==(j.fault==Fault::deny));
        // The ordinary nested two-step ring drains a speculative step
        // after callback four. It must not appear as a delivery.
        if (j.fault==Fault::cancelChild) ASSERT(gpu->unobserved>=1);
        ASSERT(foreground.size()==(j.fault==Fault::deny ? 0u : published ? 7u : 4u));
        ++checks;
    }
};


// Deliberately exercise the generated one-shot primitive directly. These are
// misuse tests within C++, never caller-visible handles in the real reader.
static U invalidUses=0;
template<class F> static void refuses(F f) {
    try { f(); }
    catch (const std::logic_error&) { ++invalidUses; return; }
    ASSERT(false);
}
static void consume_checks(Storage& m,U cut) {
    using Saved=dynamic::Continuation;
    int device=0,owner=0,other=0;
    auto read=[&](unsigned j) -> Saved::Span {
        if (j<240) return {m.tail[j].data,m.tail[j].bytes};
        if (j<480) return {const_cast<void*>(m.shared[j-240].data),m.shared[j-240].bytes};
        return {j==480 ? m.a.data() : m.b.data(),Head};
    };
    for (U fault=0;fault<9;++fault) {
        for (U i=0;i<Head;++i) { m.a[i]=Byte(i); m.b[i]=Byte(i^0x55); }
        for (U j=0;j<cut*6;++j) for (U h=0;h<8;++h)
            std::memset(m.address(j,h,N-Prefix),j+h,stride(j));
        Saved cutState;
        OscVetoStep drop{},take{};
        drop.ordinal=1; drop.discarded=1; drop.blocks=cut/10;
        take.ordinal=1; take.resumed=1;
        cutState.save(&device,&owner,N,19,drop,read);
        ASSERT(cutState.waiting() && drop.saved_layers==cut);
        if (fault==1) {
            refuses([&]{cutState.open(&device,&other,1,1,true);});
            continue;
        }
        if (fault==2) {
            refuses([&]{cutState.open(&device,&owner,1,2,true);});
            continue;
        }
        cutState.open(&device,&owner,1,1,true);
        m.a.fill(17); m.b.fill(83);
        if (fault==3) {
            ASSERT(!cutState.permit(&other,160,64,true,m.chat,240,512));
            ASSERT(!cutState.permit(&device,160,64,true,m.chat,240,512));
            refuses([&]{cutState.close();});
            continue;
        }
        ASSERT(cutState.permit(&device,160,64,true,m.chat,240,512));
        cutState.completed(true);
        cutState.close();
        auto valid=[&]{return cutState.take(&device,&owner,N,19,take,read);};
        if (fault) {
            if (fault==4) refuses([&]{cutState.take(&other,&owner,N,19,take,read);});
            if (fault==5) refuses([&]{cutState.take(&device,&other,N,19,take,read);});
            if (fault==6) refuses([&]{cutState.take(&device,&owner,N+1,19,take,read);});
            if (fault==7) refuses([&]{cutState.take(&device,&owner,N,20,take,read);});
            if (fault==8) {
                ++take.ordinal;
                refuses(valid);
                --take.ordinal;
            }
            ASSERT(!cutState.settled() && !cutState.authorized());
            refuses(valid); // Corrected input cannot revive a failed consumption.
            ASSERT(m.a.front()==17 && m.b.back()==83);
            continue;
        }
        ASSERT(valid()==cut && cutState.settled() && !cutState.authorized());
        for (U i=0;i<Head;++i) ASSERT(m.a[i]==Byte(i) && m.b[i]==Byte(i^0x55));
        m.a.fill(27); m.b.fill(18);
        refuses(valid);
        refuses([&]{cutState.save(&device,&owner,N,19,drop,read);});
        ASSERT(m.a.front()==27 && m.b.back()==18);
    }
    OscDynamicContext t{};
    OscVetoStep records[64]{};
    init_trace(&t,records,&owner,2);
    dynamic::startAttempts(t,64);
    t.split=0; refuses([&]{dynamic::startAttempts(t,64);});
    t.split=1; t.depth=2; refuses([&]{dynamic::startAttempts(t,64);});
    t.depth=1; t.capacity=63; refuses([&]{dynamic::startAttempts(t,64);});
}

int main() {
    Storage bank;
    Session({0,8,40,false,Fault::none,0,0},bank).run(true);
    Session({2,8,0,true,Fault::none,0,0},bank).run(true);
    Session({2,8,40,false,Fault::none,0,0},bank).run(true);
    for (U cut: {10u,20u,30u}) {
        consume_checks(bank,cut);
        for (bool before: {false,true}) {
            for (U k: {1u,8u,16u,63u}) for (U mode: {1u,2u})
                Session({mode,k,cut,before,Fault::none,0,0},bank).run(true);
            for (auto f: {Fault::deny,Fault::cancelChild})
                Session({2,8,cut,before,f,0,0},bank).run(true);
            for (auto f: {Fault::cancelOuter,Fault::revoke,Fault::throwAfter,Fault::childError,
                     Fault::duplicate,Fault::aliasTail,Fault::aliasPublic,Fault::aliasScratch,
                     Fault::aliasSelf,Fault::wrongLength,Fault::wrongPrefix,Fault::wrongOwner,
                     Fault::wrongSeed,Fault::wrongPitch,Fault::staleTail,Fault::stalePublic,
                     Fault::staleScratch,Fault::busy,Fault::failedPart,Fault::wrongCurrentSeed,
                     Fault::nonshared})
                Session({2,1,cut,before,f,0,0},bank).run(false);
        }
        for (U h=0;h<8;++h) for (U col=0;col<6;++col)
            Session({2,1,cut,false,Fault::corrupt,(cut-1)*6+col,h},bank).run(false);
    }
    std::printf("{\"sessions\":%u,\"accepted\":%u,\"refused\":%u,\"invalid_uses\":%u}\n",cases,checks,cases-checks,invalidUses);
}
