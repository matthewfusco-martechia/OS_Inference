#pragma once

#ifdef OS_PROJECT_DYNAMIC
#include <cstdint>
#include <stdexcept>
#ifdef OS_PROJECT_WARM
#include "WarmRing.h"
#endif
#ifdef OS_PROJECT_VETO
#include "BeforeCommit.hpp"
#endif

namespace oscilla::dynamic {

// The segment guard spans all native callbacks, submissions and outstanding
// writes. The outer guard rejects recursive dynamic sessions even during
// the one window where the serial lane can admit an ordinary private chat.
class Guard {
    bool& occupied;
public:
    explicit Guard(bool& flag) : occupied(flag) {
        if (occupied) throw std::logic_error("Decode lane is busy");
        occupied = true;
    }
    Guard(const Guard&) = delete;
    ~Guard() { occupied = false; }
};

// The seed and ordinal never leave this synchronous call as a resume
// handle. The same prompt, buffers, mapping and admission stay bound to
// begin() for both segments. Only the private host sees the drain report.
template<class GPU, class Begin, class Emit, class Pending, class AfterDrain>
bool run(GPU& gpu, bool& session, bool& decoding, uint32_t count, uint32_t first,
         uint32_t limit, uint32_t vocab, Begin begin, Emit emit, Pending pending, AfterDrain after
#ifdef OS_PROJECT_WARM
         , OscDynamicContext& trace
#endif
         ) {
    if (!count || count >= 131072 || !limit || limit > 256 || limit > 131072 - count || first >= vocab)
        throw std::invalid_argument("Invalid live generation bounds");
    Guard lifetime(session);
#ifdef OS_PROJECT_WARM
    const uint32_t initialDepth = trace.depth;
    if (initialDepth != 1 && initialDepth != 2)
        throw std::invalid_argument("Invalid research ring depth");
    trace.initial = trace.resumed = {};
#ifdef OS_PROJECT_VETO
    startAttempts(trace, limit);
#endif
#else
    constexpr uint32_t initialDepth = 2;
#endif
    uint32_t anchor = first, emitted = 0, requested = 0;
    bool stopped = false;

    auto segment = [&](bool initial) {
        Guard lane(decoding);
        if (initial) {
            emitted = 1;
            stopped = !emit(anchor);
            if (stopped || limit == 1) return;
            if (pending(emitted)) {
                requested = emitted;
                return; // No native work has been issued for the first ID.
            }
        }
        // ID k is the seed for the next write at prompt + k - 1.
        // Restart the local ring at zero, even when k == 1.
        const uint32_t start = count + emitted - 1, steps = limit - emitted;
        // On resume the final poll closed the admission window. Always
        // restore ordinary feedback and its two-entry overlap then.
        const uint32_t depth = initial ? initialDepth : 2;
#ifdef OS_PROJECT_WARM
        auto& stats = initial ? trace.initial : trace.resumed;
#endif
        uint32_t queued = 0;
        try {
            begin(anchor);
            for (uint32_t i = 0; i < steps; ++i) {
                // At most one step is still outstanding when a request
                // arrives. Stop feeding the ring, then consume that result
                // exactly once unless a real stop or cancellation intervenes.
                while ((!initial || !requested) && queued < steps && queued < i + depth) {
#ifdef OS_PROJECT_VETO
                    const auto position = start + queued;
                    if (!submitStep(gpu, trace, pending, initial, position,
                                    position - count + 1, queued, i, emitted)) {
                        // Depth one, no command was enqueued. Leave the seed,
                        // position, counters and cache at the last delivered ID.
                        requested = emitted;
                        break;
                    }
#else
                    gpu.submit(start + queued, queued);
#endif
                    ++queued;
#ifdef OS_PROJECT_WARM
                    ++stats.submitted;
                    if (queued - i > stats.max_inflight) stats.max_inflight = queued - i;
#endif
                }
                if (i == queued) break;
                anchor = gpu.wait(i);
#ifdef OS_PROJECT_WARM
                ++stats.waited;
#endif
                if (anchor >= vocab) throw std::runtime_error("Invalid greedy prediction");
                ++emitted;
                stopped = !emit(anchor);
                if (stopped) break;
                if (initial && !requested && emitted < limit && pending(emitted))
                    requested = emitted;
            }
        } catch (...) {
            gpu.finish();
            throw;
        }
        gpu.finish();
    };

    segment(true);
    const bool resume = requested && !stopped && emitted < limit;
    if ((!stopped && !resume && emitted != limit) ||
        (requested && emitted != (requested == 1 ? 1 : requested + initialDepth - 1)))
        throw std::logic_error("Unexpected live drain");
    // No decoder callback or GPU command remains active. Host failure
    // discards the continuation and must never start another segment.
    if (!after(requested, emitted, resume)) return false;
    if (resume) segment(false);
    if (!stopped && emitted != limit) throw std::logic_error("Incomplete live generation");
    return true;
}
} // namespace oscilla::dynamic
#endif
