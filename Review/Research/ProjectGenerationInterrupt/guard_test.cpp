// Optional CPU test of the *staged* C++ driver and guard. No SDK or GPU calls.
#include "DynamicDecode.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>

#ifdef NDEBUG
#error Keep assertions enabled
#endif

using oscilla::dynamic::CommitGate;
constexpr unsigned promptSize = 32704, stopAt = 21;
static uint64_t ticks;
enum class When { early, final, late, absent };
enum class After { resume, abandon };

struct Fake {
    unsigned trigger;
    When arrival;
    bool armed, pending = false, running = false;
    unsigned submitted = 0, waited = 0, seed = 0;
    std::array<unsigned, 3> slot{}, predictions{};
    std::vector<std::pair<unsigned,unsigned>> writes;
    unsigned cuts = 0;

    Fake(unsigned k, When at, bool enable) : trigger(k), arrival(at), armed(enable) {}

    void start(unsigned id) {
        assert(!running);
        running = true;
        seed = id;
        submitted = waited = 0;
    }

    bool submitGuarded(unsigned pos, unsigned step, CommitGate* gate) {
        auto& r = gate->record;
        assert(running && step == submitted && pos == promptSize + writes.size());
        const bool target = !r.resumed && r.ordinal == trigger;
        const bool idle = submitted == waited;
        const auto oldSlots = slot, oldPredictions = predictions;
        const auto oldWrites = writes;
        auto abandon = [&] {
            assert(!r.published && idle && oldSlots == slot && predictions == oldPredictions);
            assert(writes == oldWrites && submitted == step && seed == r.ordinal);
            ++cuts;
            return false;
        };
        if (target && arrival == When::early) pending = true;
        if (gate->hint && step && gate->interrupt(true,idle)) {
            r.layers = 8;
            return abandon();
        }
        if (target && arrival == When::final) pending = true;
        r.layers = 40;
        if (gate->discard(true,idle)) return abandon();
        if (target && arrival == When::late) pending = true;
        slot[step % 3] = pos;
        r.published = 1;
        ++submitted;
        writes.emplace_back(pos,seed);
        predictions[step % 3] = ++seed;
        return true;
    }

    unsigned wait(unsigned step) {
        assert(running && step == waited && waited < submitted);
        ++waited;
        return predictions[step % 3];
    }
    void finish() { assert(running); running = false; }

    void test(After decision) {
        using oscilla::dynamic::run;
        std::array<OscVetoStep,64> log{};
        OscDynamicContext trace{};
        trace.depth = 1;
        trace.recheck = armed;
        trace.attempts = log.data();
        trace.capacity = log.size();
        trace.uptime_ns = [] { return ++ticks; };
        bool session = false, lane = false, drained = false;
        unsigned ids = 0;
        const bool expectedCut = armed && (arrival == When::early || arrival == When::final);
        const bool paused = arrival != When::absent;
        const unsigned boundary = paused ? trigger + !expectedCut : stopAt;
        const bool ok = run(*this,session,lane,promptSize,1,64,256,
            [&](unsigned anchor) {
                assert(session && lane && anchor == ids);
                if (drained) assert(decision != After::abandon && writes.size() == boundary-1);
                start(anchor);
            },
            [&](unsigned id) { ++ids; assert(session && lane && id == ids); return ids < stopAt; },
            [&](unsigned k) { assert(lane && k == ids); return pending; },
            [&](unsigned request, unsigned n, bool resume) {
                assert(!drained && !lane && session && !running && waited == submitted);
                assert(n == boundary && resume == paused && request == (paused ? n : 0));
                assert(writes.size() == n-1 && trace.initial.waited == n-1 && cuts == expectedCut);
                if (expectedCut) {
                    auto& item = log[trigger-1];
                    assert(item.discarded && !item.published);
                    assert(item.layers == (arrival == When::early ? 8u : 40u));
                }
                // A negative host revalidation or parent cancellation blocks resume.
                drained = true;
                pending = false;
                return decision != After::abandon;
            },trace);
        assert(!session && !lane && !running && drained && ok == (decision != After::abandon));
        assert(ids == (ok ? stopAt : boundary));
        assert(trace.committed == writes.size() && trace.discarded == cuts);
        assert(trace.attempted == trace.committed + cuts);
        assert(trace.initial.max_inflight == 1);
        assert(trace.resumed.max_inflight == (ok && paused ? 2u : 0u));
        for (unsigned i=0; i<writes.size(); ++i)
            assert(writes[i] == std::make_pair(promptSize+i,i+1));
        if (ok && paused) {
            auto& first = log[trace.initial.submitted + cuts];
            assert(first.step == 0 && first.resumed && first.ordinal == boundary && !first.layer8_ns);
        }
    }
};

int main() {
    for (unsigned k : {8u,16u})
        for (bool armed : {false,true})
            for (auto at : {When::early,When::final,When::late,When::absent})
                for (auto after : {After::resume,After::abandon})
                    Fake(k,at,armed).test(after);
    int calls = 0;
    OscVetoStep r{};
    r.step = 7;
    r.ordinal = 8;
    CommitGate gate{r, [] { return ++ticks; }, &calls,
        [](void* ctx, uint32_t) { ++*static_cast<int*>(ctx); return true; }};
    for (int bad = 0; bad < 5; ++bad) {
        r.resumed = bad == 2;
        r.published = bad == 3;
        r.step = bad == 4 ? 0 : 7;
        try {
            (void)gate.interrupt(bad != 0,bad != 1);
            assert(false);
        } catch (const std::logic_error&) {}
        assert(!calls && !r.layer8_ns);
    }
}
