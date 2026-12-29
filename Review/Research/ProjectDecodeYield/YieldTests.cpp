// Compile with the generated WarmRing.h, BeforeCommit.hpp and DynamicDecode.hpp.
#include "DynamicDecode.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>
using namespace oscilla::dynamic;

namespace {
uint64_t tick = 0;
uint64_t stamp() { return ++tick; }
template<class Fn> void fail(Fn f) {
    bool caught = false;
    try { f(); } catch (const std::exception&) { caught = true; }
    assert(caught);
}
using Column = std::array<unsigned, 40>;
struct Device {
    std::array<OscVetoStep,64> steps{};
    OscDynamicContext trace{};
    bool busy = false, submitting = false, attached = false, resumed = false;
    bool abort = false, fault = false;
    unsigned prompt, trigger, requestAt, polls = 0, submitted = 0, complete = 0;
    std::vector<unsigned> ids, predictions;
    std::array<Column,64> kv{};
    unsigned seed = 0;
    Device(unsigned n,unsigned k,unsigned check,bool split) : prompt(n),trigger(k),requestAt(check) {
        trace.attempts = steps.data();
        trace.capacity = steps.size();
        trace.depth = trace.recheck = 1;
        trace.split = split;
        trace.uptime_ns = stamp;
    }
    unsigned row(unsigned pos, unsigned layer, unsigned previous) {
        return (pos * 13 + layer * 257 + previous * 53) % 152000 + 1;
    }
    void write(unsigned position, unsigned lo, unsigned hi) {
        for (unsigned l = lo; l < hi; ++l)
            kv.at(position-prompt)[l] = row(position,l,seed);
    }
    bool submitGuarded(uint32_t pos, uint32_t step, CommitGate *g) {
        const unsigned k = pos - prompt + 1;
        assert(busy && submitting && attached && g && g->record.ordinal == k);
        assert(step == submitted && (!g->split || (k == ids.size() && submitted == complete)));
        if (g->split) {
            for (unsigned end = 10; end <= 30; end += 10) {
                if (g->boundary(true, true, end, [&](OscYieldBlock& block) {
                    block.commit_ns = stamp();
                    write(pos,end-10,end);
                    block.completed_ns = stamp();
                    if (fault && k == trigger && end == 20) throw std::runtime_error("device error");
                })) return false;
            }
        }
        if (g->discard(true,submitted == complete)) return false;
        write(pos,g->split ? 30 : 0,40);
        seed = kv.at(k-1).back();
        ++submitted;
        predictions.push_back(seed);
        return true;
    }
    unsigned wait(unsigned i) {
        assert(i == complete && complete < submitted);
        return predictions.at(complete++);
    }
    void finish() {
        assert(attached && submitting && busy);
        attached = false;
        seed = 0;
        predictions.clear();
    }
    void audit() {
        assert(!ids.empty() && ids.front()==11);
        for (unsigned a=0; a+1<ids.size(); ++a) {
            for (unsigned layer=0; layer<40; ++layer)
                assert(kv[a][layer] == row(prompt+a,layer,ids[a]));
            assert(ids[a+1]==kv[a].back());
        }
    }
    bool run() {
        return oscilla::dynamic::run(*this,busy,submitting,prompt,11,64,152064,
            [&](uint32_t token) {
                assert(busy && submitting && !attached && token == ids.back());
                attached = true;
                submitted = complete = 0;
                seed = token;
            },[&](uint32_t id) {
                ids.push_back(id);
                return ids.size() < 25;
            },[&](uint32_t k) {
                assert(attached || k == 1);
                assert(!resumed && k == ids.size());
                return requestAt && k == trigger && ++polls == requestAt;
            },[&](uint32_t req,uint32_t k,bool resume) {
                assert(busy && !attached && !submitting && k == ids.size());
                assert(resume == bool(requestAt));
                audit();
                if (resume) {
                    assert(req==k && req==trigger);
                    assert(trace.initial.submitted == k-1 && trace.initial.waited == k-1);
                    const unsigned prefix = requestAt < 3 ? 0 : (requestAt-1)/2;
                    if (requestAt>=2) {
                        assert(steps.at(k-1).blocks==prefix && trace.discarded == 1);
                        assert(steps.at(k-1).discarded && !steps.at(k-1).resumed);
                    }
                    // Poison the entire unpublished row. Resumption must overwrite
                    // all 40 layers before the new prediction is observable.
                    for (unsigned l=0;l<40;++l)
                        assert((kv.at(k-1)[l]>0) == (l < prefix*10));
                    kv.at(k-1).fill(0xdeadbeef);
                    seed=99;
                    resumed = true;
                }
                return !abort;
            },trace);
    }
};
} // namespace

int main() {
    for (unsigned n : {8192u,32704u}) {
        Device base(n,8,0,false);
        assert(base.run());
        base.audit();
        for (unsigned trigger : {1u,8u,16u}) {
            for (unsigned hint=0;hint<=8;++hint) {
                Device d(n,trigger,hint,true);
                assert(d.run() && !d.busy && !d.submitting && !d.attached);
                d.audit();
                assert(d.ids == base.ids && d.steps.front().ordinal == 1);
                for (unsigned j=0;j+1<d.ids.size();++j) assert(d.kv[j]==base.kv[j]);
                for (unsigned j=0;j<d.trace.attempted;++j) {
                    auto& s = d.steps[j];
                    if (s.resumed) assert(!s.blocks && !s.rechecked);
                    if (s.rechecked && !s.discarded) assert(s.blocks == 3);
                }
            }
            Device stopped(n,trigger,5,true);
            stopped.abort = true;
            assert(!stopped.run() && stopped.ids.size()==trigger && !stopped.trace.resumed.submitted);
            stopped.audit();
            Device error(n,trigger,0,true);
            error.fault = true;
            fail([&]{error.run();});
            assert(!error.attached && !error.busy && !error.submitting && !error.resumed);
            error.audit();
        }
    }
    OscVetoStep raw{};
    CommitGate g{raw,stamp,nullptr,[](void*,unsigned){return false;}};
    auto noop=[](OscYieldBlock&){};
    fail([&]{g.boundary(true,true,10,noop);});
    g.split = true;
    fail([&]{g.boundary(false,true,10,noop);});
    fail([&]{g.boundary(true,false,10,noop);});
    fail([&]{g.boundary(true,true,20,noop);});
    fail([&]{g.boundary(true,true,10,noop);});
    fail([&]{g.discard(true,true);});
    puts("54 split schedules, 6 aborts, 6 device failures and 6 invalid boundaries verified");
}
