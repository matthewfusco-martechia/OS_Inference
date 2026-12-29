// Compiles the generated DynamicDecode and CommitGate directly. No device API.
#include "DynamicDecode.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

namespace {
using namespace oscilla::dynamic;
uint64_t now;
uint64_t stamp() { return ++now; }
template<class F> void reject(F f) {
    try { f(); } catch (const std::exception&) { return; }
    assert(false && "unexpected acceptance");
}
enum Fault { None, Denied, Cancelled, Encode, BadWait, LostResource, SubmitAlias, Busy };
using Row=std::array<unsigned,40>;

struct Device {
    static constexpr unsigned n=8192;
    std::array<OscVetoStep,64> steps{};
    OscDynamicContext trace{};
    bool live=false, inLoop=false, attached=false, resumed=false;
    unsigned k, trigger, polls=0, queued=0, completed=0, seed=0, foreground=0;
    unsigned inFlight=0, launched=0, waited=0, cpuOverlap=0;
    Fault fault;
    std::array<Row,64> rows{};
    std::vector<unsigned> ids, predictions;
    struct Command {
        Device* owner;
        unsigned position, lo, hi, seed;
        bool retained=true, submitted=false, finished=false;
    };
    explicit Device(bool pipeline, unsigned ordinal=8, unsigned poll=0, Fault f=None)
        : k(ordinal), trigger(poll), fault(f) {
        trace.attempts=steps.data();
        trace.capacity=steps.size();
        trace.uptime_ns=stamp;
        trace.split=trace.recheck=trace.depth=1;
        trace.pipeline=pipeline;
    }
    unsigned value(unsigned pos,unsigned layer,unsigned previous) {
        return (pos*29+layer*197+previous*53)%152000+1;
    }
    void write(const Command& c) {
        assert(live && inLoop && attached && seed==c.seed);
        for (unsigned j=c.lo;j<c.hi;j++)
            rows.at(c.position-n)[j]=value(c.position,j,c.seed);
    }
    static bool fresh(Command* c) noexcept { return c->retained && !c->submitted; }
    static void commit(Command* c) noexcept {
        Device& d=*c->owner;
        assert(!d.inFlight && fresh(c));
        c->submitted=true;
        d.launched++;
        d.inFlight++;
    }
    static bool waitPartial(Command* c) noexcept {
        Device& d=*c->owner;
        assert(c->submitted && c->retained && !c->finished && d.inFlight==1);
        d.write(*c);
        c->finished=true;
        d.inFlight--;
        d.waited++;
        return !(d.fault==BadWait && c->position+1-n==d.k && c->hi==10);
    }
    bool submitGuarded(uint32_t pos,uint32_t step,CommitGate* gate) {
        const unsigned ord=pos+1-n;
        assert(live && inLoop && attached && gate->record.ordinal==ord && step==queued);
        assert(!gate->split || (queued==completed && ord==ids.size()));
        // Commands and referenced storage outlive the draining guard.
        std::array<Command,9> commands{};
        PartialFlight<Command*> previous(fresh,commit,waitPartial);
        const unsigned cuts=gate->split ? gate->cuts() : 0;
        for (unsigned j=0;j<=cuts;++j) {
            const unsigned lo=j*gate->stride(), hi=j==cuts ? 40 : lo+gate->stride();
            Command* c=&commands[j];
            *c={this,pos,lo,hi,seed};
            if (gate->pipelined && j) {
                assert(previous.busy() && inFlight==1 && !commands[j-1].finished);
                ++cpuOverlap;
            } else assert(!inFlight);
            bool idle=queued==completed;
            if (ord==k && j==1) {
                if (fault==Encode) throw std::runtime_error("under construction");
                if (fault==LostResource) c->retained=false;
                if (fault==SubmitAlias) c=&commands[0];
                if (fault==Busy) idle=false;
            }
            const bool stop=j<cuts ? gate->boundary(previous,c,idle,hi)
                                   : gate->finishEncoded(previous,c,idle);
            if (stop) {
                assert(!previous.busy() && !inFlight && gate->record.discarded);
                // A post-drain control stop follows a real committed command.
                // A pipeline stop always discards a distinct, untouched one.
                if (gate->pipelined) assert(!c->submitted && !c->finished);
                return false;
            }
            if (j==cuts) {
                assert(!inFlight && !previous.busy());
                write(*c);
                seed=rows.at(ord-1).back();
                ++queued;
                predictions.push_back(seed);
            }
        }
        return true;
    }
    unsigned wait(unsigned i) {
        assert(i==completed && i<queued && !inFlight);
        return predictions.at(completed++);
    }
    void finish() {
        assert(live && attached && inLoop && !inFlight && launched==waited);
        predictions.clear(); attached=false; seed=0;
    }
    void audit() {
        assert(!ids.empty() && ids.front()==11);
        for (unsigned j=0;j+1<ids.size();++j) {
            for (unsigned l=0;l<40;++l)
                assert(rows[j][l]==value(n+j,l,ids[j]));
            assert(ids[j+1]==rows[j].back());
        }
    }
    bool run() {
        return oscilla::dynamic::run(*this,live,inLoop,n,11,64,152064,
            [&](unsigned token) {
                assert(live && inLoop && !attached && !inFlight && token==ids.back());
                seed=token; attached=true; queued=completed=0;
            },[&](unsigned id) {
                assert(!inFlight); ids.push_back(id); return ids.size()<25;
            },[&](unsigned ordinal) {
                assert(!inFlight && !resumed && ordinal==ids.size());
                return trigger && ordinal==k && ++polls==trigger;
            },[&](unsigned request,unsigned emitted,bool resume) {
                assert(live && !inLoop && !inFlight && !attached && emitted==ids.size());
                assert(resume==bool(trigger) && launched==waited);
                audit();
                if (!resume) return true;
                assert(request==k && emitted==k && trace.initial.submitted==k-1
                       && trace.initial.waited==k-1);
                unsigned done=0;
                if (trigger>1) {
                    const auto& s=steps[k-1];
                    done=trace.pipeline ? trigger-2 : (trigger-1)/2;
                    assert(s.discarded && trace.discarded==1 && !s.resumed && s.blocks==done);
                    assert(s.prepared_ns && s.encoded_ns>=s.prepared_ns);
                    if (trace.pipeline && done) {
                        auto& b=s.trace[done-1];
                        assert(b.commit_ns<s.prepared_ns && s.prepared_ns<b.completed_ns
                               && b.completed_ns<=s.encoded_ns);
                    }
                }
                for (unsigned j=0;j<40;++j)
                    assert((rows[k-1][j]>0)==(j<done*(trace.pipeline?5:10)));
                if (fault==Denied || fault==Cancelled) return false;
                // No active bytes from a discarded partial can become output.
                // Poison even its last row and the feedback seed before resume.
                rows[k-1].fill(0xdeadbeef);
                seed=99; foreground++; resumed=true;
                return true;
            },trace);
    }
    void clean() {
        assert(!attached && !live && !inLoop && !inFlight && launched==waited);
        audit();
    }
};
} // namespace

int main() {
    Device reference(false);
    reference.trace.split=reference.trace.recheck=0;
    assert(reference.run());
    reference.clean();
    for (bool pipe : {false,true}) for (auto ordinal : {1u,8u,16u}) {
        for (unsigned hint=0;hint<=(pipe?10u:8u);++hint) {
            Device d(pipe,ordinal,hint);
            assert(d.run());
            d.clean();
            assert(d.ids==reference.ids && d.foreground==unsigned(hint!=0));
            for (unsigned j=0;j+1<d.ids.size();j++) assert(d.rows[j]==reference.rows[j]);
            for (unsigned j=0;j<d.trace.attempted;++j) {
                const auto& s=d.steps[j];
                if (s.resumed) assert(!s.blocks && !s.rechecked);
                if (s.rechecked && !s.discarded) assert(s.blocks==(pipe?8u:3u));
            }
        }
    }
    for (auto fault : {BadWait,Encode,LostResource,SubmitAlias,Busy}) {
        Device d(true,16,0,fault);
        reject([&]{d.run();});
        d.clean();
        assert(d.ids.size()==16 && !d.resumed && !d.foreground);
    }
    for (auto fault : {Denied,Cancelled}) {
        Device d(true,16,10,fault); // after layer 40, newly encoded head never committed
        assert(!d.run());
        d.clean();
        const auto& s=d.steps[15];
        assert(!d.resumed && !d.trace.resumed.submitted && !d.foreground && d.ids.size()==16);
        assert(s.blocks==8 && !s.prepared_layer && s.discarded);
        std::printf("{\"after_drain\":\"%s\",\"discarded_unsubmitted\":%u,"
                    "\"full_commands\":%u,\"partial_committed\":%u,\"partial_waited\":%u,"
                    "\"ids\":%zu,\"foreground\":%u,\"resumed\":%u}\n",
                    fault==Denied?"denied":"cancelled", d.trace.discarded,d.trace.committed,
                    d.launched,d.waited,d.ids.size(),d.foreground,d.trace.resumed.submitted);
    }
    Device invalid(true);
    invalid.trace.split=0;
    reject([&]{invalid.run();});
}
