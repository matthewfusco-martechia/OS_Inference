// Model-free two-entry command ring exercising the actual segment driver.
// This records logical positions and overwrites the feedback pool between
// segments to detect accidental reliance on the last GPU result.
#include "DynamicDecode.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

namespace {
using IDs = std::vector<uint32_t>;
using Writes = std::vector<std::pair<uint32_t, uint32_t>>;
constexpr uint32_t vocab = 151936;
#ifdef OS_PROJECT_WARM
OscDynamicContext trace{};
const auto& depth = trace.depth;
#else
constexpr uint32_t depth = 2;
#endif
uint32_t prediction(uint32_t seed, uint32_t position) {
    return (seed * 97 + position) % vocab;
}

struct Ring {
    bool session = false, decoding = false, active = false;
    uint32_t seed = 0, prefix = 0, next = 0, completed = 0, calls = 0;
    unsigned fault = 0;
    std::array<uint32_t, 2> pending{};
    Writes writes;

    void begin(uint32_t id) {
        assert(session && decoding && !active);
        active = true;
        seed = id;
        next = completed = 0;
        ++calls;
        if (fault == 1) throw std::runtime_error("begin");
    }
    void submit(uint32_t position, uint32_t step) {
        assert(active && decoding && position >= prefix && step == next && next - completed < 2);
        writes.emplace_back(position - prefix, seed);
        seed = prediction(seed, position);
        pending[next++ % 2] = seed;
        if (fault == 2) throw std::runtime_error("submit");
    }
    uint32_t wait(uint32_t step) {
        assert(active && decoding && step == completed && completed < next);
        if (fault == 3) throw std::runtime_error("wait");
        if (fault == 4) return vocab;
        return pending[completed++ % 2];
    }
    void finish() {
        assert(active && decoding);
        completed = next;
        active = false;
        seed = 0;
        pending.fill(vocab);
        if (fault == 5) throw std::runtime_error("finish");
    }
};

template<class Operation>
void rejects(Operation op) {
    try { op(); assert(false); }
    catch (const std::exception&) {}
}

void check(uint32_t n, uint32_t prefix, uint32_t limit, uint32_t arrival, uint32_t stop,
           bool cancel = false) {
    const auto deliver = std::min(limit, stop);
    const auto requested = arrival && arrival < deliver ? arrival : 0;
    const auto drain = requested ? (requested == 1 ? 1 : requested + depth - 1) : deliver;
    const bool resume = requested && drain < deliver;
    Ring gpu;
    gpu.prefix = prefix;
    IDs ids;
    bool after = false;
    const bool ok = oscilla::dynamic::run(gpu, gpu.session, gpu.decoding, n, 77, limit, vocab,
        [&](uint32_t seed) { gpu.begin(seed); },
        [&](uint32_t id) {
            assert(gpu.session && gpu.decoding && after == (ids.size() >= drain));
            if (ids.empty()) {
                rejects([&] { oscilla::dynamic::Guard attempt(gpu.decoding); });
                assert(id == 77);
            } else {
                assert(id == prediction(ids.back(), n + uint32_t(ids.size()) - 1));
            }
            ids.push_back(id);
            return ids.size() < stop;
        },
        [&](uint32_t id) {
            assert(gpu.decoding && !after && ids.size() == id);
            return arrival == id;
        },
        [&](uint32_t req, uint32_t k, bool canResume) {
            assert(gpu.session && !gpu.active && !gpu.decoding && gpu.next == gpu.completed && !after);
            assert(req == requested && k == drain && ids.size() == k && canResume == resume);
            rejects([&] { oscilla::dynamic::Guard recursive(gpu.session); });
            // No speculative write past the active boundary on a yield.
            if (req) assert(gpu.writes.size() == k - 1);
            oscilla::dynamic::Guard chat(gpu.decoding);
            gpu.seed = 123456;
            gpu.pending.fill(777);
            after = true;
            return !cancel;
        }
#ifdef OS_PROJECT_WARM
        , trace
#endif
        );
    assert(ok != cancel && after && !gpu.active && !gpu.decoding && !gpu.session);
    assert(ids.size() == (cancel ? drain : deliver));
#ifdef OS_PROJECT_WARM
    const uint32_t before = drain - 1 + (depth == 2 && !requested && drain > 1 && drain < limit);
    const uint32_t tail = resume && !cancel ? deliver - drain : 0;
    const uint32_t resumed = tail + (tail && deliver < limit);
    assert(trace.initial.submitted == before && trace.initial.waited == drain - 1);
    assert(trace.initial.max_inflight == std::min(depth, before));
    assert(trace.resumed.submitted == resumed && trace.resumed.waited == tail);
    assert(trace.resumed.max_inflight == std::min(2u, resumed));
    assert(gpu.writes.size() == before + resumed);
#endif
    // An ordinary EOS can drain one speculative result, never deliver it.
    assert(gpu.writes.size() >= ids.size() - 1 && gpu.writes.size() <= ids.size());
    if (stop >= limit || cancel) assert(gpu.writes.size() == ids.size() - 1);
    for (size_t i = 0; i < gpu.writes.size(); ++i)
        assert(gpu.writes[i] == std::make_pair(n - prefix + uint32_t(i), ids[i]));
}

void failures() {
    Ring gpu;
    auto invoke = [&](uint32_t n, uint32_t limit) {
        (void)oscilla::dynamic::run(gpu, gpu.session, gpu.decoding, n, 77, limit, vocab,
            [&](uint32_t seed) { gpu.begin(seed); }, [](uint32_t) { return true; },
            [](uint32_t) { return false; }, [](uint32_t, uint32_t, bool) { return true; }
#ifdef OS_PROJECT_WARM
            , trace
#endif
            );
    };
#ifdef OS_PROJECT_WARM
    const auto normal = depth;
    for (auto invalid : {0u, 3u, 256u}) {
        trace.depth = invalid;
        rejects([&] { invoke(8192, 4); });
        assert(!gpu.active && !gpu.decoding && !gpu.session && gpu.calls == 0);
    }
    trace.depth = normal;
#endif
    rejects([&] { invoke(8192, 0); });
    rejects([&] { invoke(8192, 257); });
    rejects([&] { invoke(0, 2); });
    rejects([&] { invoke(131071, 2); });
    gpu.decoding = true;
    rejects([&] { invoke(8192, 5); });
    assert(gpu.decoding && !gpu.session && gpu.calls == 0);
    gpu.decoding = false;
    for (unsigned fault = 1; fault <= 5; ++fault) {
        gpu.fault = fault;
        rejects([&] { invoke(8192, 7); });
        assert(!gpu.active && !gpu.decoding && !gpu.session);
        gpu.fault = 0;
        invoke(8192, 7);
    }
}
} // namespace

static void exercise() {
    unsigned count = 0;
    for (uint32_t limit = 1; limit <= 256; ++limit)
        for (uint32_t at = 0; at <= limit; ++at) {
            const auto n = limit % 2 ? 8192u : 32704u;
            check(n, at % 2 ? (n == 8192 ? 6144 : 30660) : 0, limit, at, limit + 1);
            ++count;
        }
    for (auto n : {8192u, 32704u})
        for (auto prefix : {0u, n == 8192 ? 6144u : 30660u})
            for (auto at : {1u, 2u, 4u, 27u, 28u, 63u, 64u}) {
                for (auto stop : {1u, 2u, 4u, 5u, 27u, 28u, 64u}) {
                    check(n, prefix, 64, at, stop);
                    ++count;
                }
                check(n, prefix, 64, at, 65, true);
                ++count;
            }
    failures();
    std::printf("PASS %u dynamic CPU traces, limits 1-256, EOS, denial, cancellation and five faults\n", count);
}

int main() {
#ifdef OS_PROJECT_WARM
    for (auto d : {1u, 2u}) {
        trace.depth = d;
        std::printf("Depth %u ", d);
        exercise();
    }
#else
    exercise();
#endif
}
