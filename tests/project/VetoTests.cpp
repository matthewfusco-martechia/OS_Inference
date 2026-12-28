// CPU-only state machine. Nothing changes until the fake command commits.
#include "DynamicDecode.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

namespace {
using namespace oscilla::dynamic;
uint64_t ticks;
constexpr unsigned vocab = 151936;
unsigned predict(unsigned seed, unsigned position) { return (seed * 97 + position) % vocab; }
template<class F> void reject(F f) {
    try { f(); } catch (const std::exception&) { return; }
    assert(false);
}

enum class Arrival { none, callback, encoding, afterCheck, afterCommit };
enum class Fault { none, encoding, recheck, wrongReturn, missedGate, wait, finish, emit };
struct Device {
    unsigned prompt = 8192, prefix = 6144, trigger = 8, stop = 28;
    Arrival arrival = Arrival::encoding;
    Fault fault = Fault::none;
    bool session = false, decoding = false, active = false, waiting = false;
    bool after = false, abort = false;
    unsigned next = 0, completed = 0, seed = 0, checks = 0;
    std::array<unsigned, 3> predictions{};
    std::array<OscVetoStep, 256> attempts{};
    OscDynamicContext trace{};
    std::vector<unsigned> ids;
    std::vector<std::pair<unsigned,unsigned>> writes;
    Device() {
        trace.capacity = attempts.size();
        trace.attempts = attempts.data();
        trace.uptime_ns = [](){ return ++ticks; };
        trace.depth = trace.recheck = 1;
    }
    void begin(unsigned token) {
        assert(session && decoding && !active && token == ids.back());
        assert(!after || (seed == vocab && writes.size() == ids.size()-1));
        next = completed = 0;
        seed = token;
        active = true;
    }
    bool submitGuarded(unsigned position, unsigned step, CommitGate *gate) {
        assert(session && decoding && active && gate && next == step);
        assert(position == prompt + writes.size() && position >= prefix);
        assert(gate->record.ordinal == position - prompt + 1);
        const bool open = !after && trace.recheck;
        assert(bool(gate->hint) == open);
        assert(!open || (next == completed && ids.size() == gate->record.ordinal));
        const bool target = !after && gate->record.ordinal == trigger;
        if (fault == Fault::encoding) throw std::runtime_error("encode");
        if (fault == Fault::missedGate) return false;
        if (target && arrival == Arrival::encoding) waiting = true;
        if (gate->discard(true, next == completed)) {
            assert(target && open && seed == ids.back() && writes.size() == trigger - 1);
            return fault == Fault::wrongReturn;
        }
        if (target && arrival == Arrival::afterCheck) waiting = true;
        writes.emplace_back(position - prefix, seed);
        seed = predict(seed, position);
        predictions[next++ % 3] = seed;
        if (target && arrival == Arrival::afterCommit) waiting = true;
        return true;
    }
    unsigned wait(unsigned step) {
        assert(active && step == completed && completed < next);
        if (fault == Fault::wait) throw std::runtime_error("wait");
        return predictions[completed++ % 3];
    }
    void finish() {
        assert(active && decoding);
        completed = next;
        active = false;
        seed = vocab;
        predictions.fill(vocab);
        if (fault == Fault::finish) throw std::runtime_error("finish");
    }
    bool run(unsigned limit) {
        return oscilla::dynamic::run(*this,session,decoding,prompt,77,limit,vocab,
            [&](unsigned token) { begin(token); },
            [&](unsigned token) {
                assert(session && decoding);
                assert(token == (ids.empty() ? 77 : predict(ids.back(),prompt + ids.size() - 1)));
                if (!ids.empty() && fault == Fault::emit) throw std::runtime_error("emit");
                ids.push_back(token);
                if (arrival == Arrival::callback && ids.size() == trigger) waiting = true;
                return ids.size() < stop;
            },
            [&](unsigned ordinal) {
                assert(ordinal == ids.size() && !after && session && decoding);
                ++checks;
                if (waiting && fault == Fault::recheck) throw std::runtime_error("hint");
                return waiting;
            },
            [&](unsigned request, unsigned delivered, bool resume) {
                assert(session && !decoding && !active && next == completed && !after);
                assert(delivered == ids.size());
                if (request) {
                    assert(waiting && request == delivered && writes.size() == delivered-1);
                    assert(request == trigger + (arrival == Arrival::callback ||
                           (arrival == Arrival::encoding && trace.recheck) ? 0 : 1));
                    assert(resume);
                } else assert(!resume);
                reject([&]{ Guard recurse(session); });
                Guard privateLane(decoding);
                seed = vocab;
                predictions.fill(17);
                after = true;
                return !abort;
            },trace);
    }
    void clean() const {
        assert(!session && !active && !decoding && next == completed);
    }
    void test(unsigned limit) {
        assert(run(limit) == !abort);
        clean();
        const auto deliver = std::min(limit,stop);
        const bool veto = trace.recheck && arrival == Arrival::encoding && trigger < deliver;
        assert(after && ids.size() == (veto && abort ? trigger : deliver));
        assert(trace.discarded == unsigned(veto) && trace.committed == writes.size());
        assert(trace.attempted == trace.committed + trace.discarded && trace.attempted <= limit);
        assert(trace.initial.submitted == trace.initial.waited);
        assert(trace.initial.submitted + trace.resumed.submitted == writes.size());
        assert(trace.initial.waited + trace.resumed.waited == ids.size()-1);
        assert(writes.size() == ids.size()-1 ||
               (!abort && deliver < limit && trace.resumed.waited && writes.size() == ids.size()));
        for (unsigned i=0; i<writes.size(); ++i)
            assert(writes[i] == std::make_pair(prompt-prefix+i,ids[i]));
        for (unsigned i=0, ordinal=1; i<trace.attempted; ++i) {
            const auto& r = attempts[i];
            assert(r.ordinal == ordinal);
            assert(r.attempted_ns < r.encoded_ns && r.encoded_ns < r.resolved_ns);
            assert(r.rechecked == unsigned(!r.resumed && trace.recheck));
            if (r.discarded) {
                assert(veto && !r.resumed && r.ordinal == trigger && r.step == trigger-1);
                if (!abort) assert(attempts[i+1].resumed && !attempts[i+1].step);
            } else ++ordinal;
        }
    }
};

void boundaries() {
    for (auto fault : {Fault::encoding, Fault::recheck, Fault::wrongReturn,
                       Fault::missedGate, Fault::wait, Fault::finish, Fault::emit}) {
        Device d;
        d.fault = fault;
        reject([&] { d.run(64); });
        d.clean();
        assert(!d.after);
    }
    for (unsigned i=0; i<6; ++i) {
        Device d;
        if (i==0) d.trace.depth = 2;
        if (i==1) d.trace.recheck = 2;
        if (i==2) d.trace.capacity = 63;
        if (i==3) d.trace.capacity = 257;
        if (i==4) d.trace.uptime_ns = nullptr;
        if (i==5) d.trace.attempts = nullptr;
        reject([&] { d.run(64); });
        d.clean();
        assert(d.writes.empty() && d.ids.empty());
    }
    OscVetoStep record{};
    bool called = false;
    CommitGate gate{record, [](){ return ++ticks; }, &called,
                    [](void *p, uint32_t){ *static_cast<bool *>(p)=true; return true; }};
    reject([&]{ gate.discard(false,true); });
    reject([&]{ gate.discard(true,false); });
    assert(!called && !record.encoded_ns);
    assert(gate.discard(true,true) && called);
    reject([&]{ gate.discard(true,true); });
}
} // namespace

int main() {
    unsigned count = 0;
    for (auto limit = 1u; limit<=256; ++limit)
        for (auto trigger : {1u, limit/2+1, limit})
            for (bool recheck : {false,true}) {
                Device d;
                d.stop = 257;
                d.trigger = trigger;
                d.trace.recheck = recheck;
                d.test(limit);
                ++count;
            }
    for (unsigned n : {8192u,32704u})
        for (unsigned prefix : {0u,n==8192 ? 6144u : 30660u})
            for (auto arrival : {Arrival::none,Arrival::callback,Arrival::encoding,
                                 Arrival::afterCheck,Arrival::afterCommit})
                for (auto trigger : {1u,8u,16u,20u,21u,63u,64u})
                    for (bool recheck : {false,true}) {
                        Device d;
                        d.prompt=n;
                        d.prefix=prefix;
                        d.stop=n==8192 ? 28 : 21;
                        d.arrival=arrival;
                        d.trigger=trigger;
                        d.trace.recheck=recheck;
                        d.test(64);
                        ++count;
                    }
    Device cancelled;
    cancelled.abort=true;
    cancelled.test(64);
    assert(cancelled.after && cancelled.trace.discarded && !cancelled.trace.resumed.submitted);
    boundaries();
    std::printf("PASS %u traces plus cancellation, bad capabilities, occupied slot and failures\n", count);
}
