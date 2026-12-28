#pragma once

#ifdef OS_PROJECT_VETO
#if !defined(OS_PROJECT_WARM) || !defined(OS_PROJECT_DYNAMIC)
#error OS_PROJECT_VETO requires the private warmed dynamic decoder
#endif
#include "WarmRing.h"
#include <stdexcept>

namespace oscilla::dynamic {

// Stack-only gate. No command, queue, cache pointer or callback is retained.
// The backend invokes this exactly once after encoding and before submission.
struct CommitGate {
    OscVetoStep& record;
    uint64_t (*clock)();
    void *context;
    bool (*hint)(void *, uint32_t);

    bool discard(bool unqueued, bool idle) {
        if (!unqueued || record.encoded_ns || (hint && !idle))
            throw std::logic_error("Unsafe precommit state");
        record.encoded_ns = clock();
        if (hint) {
            record.rechecked = 1;
            record.discarded = hint(context, record.ordinal);
        }
        return record.discarded;
    }
};

inline void startAttempts(OscDynamicContext& trace, uint32_t limit) {
    // At most limit-1 commits (including a possible speculative EOS step)
    // plus a single abandoned encoding before the one allowed continuation.
    if (!trace.uptime_ns || !trace.attempts || trace.capacity < limit ||
        trace.capacity > 256 || trace.recheck > 1 || (trace.recheck && trace.depth != 1))
        throw std::invalid_argument("Invalid command observation window");
    trace.attempted = trace.discarded = trace.committed = 0;
}

template<class GPU, class Pending>
bool submitStep(GPU& gpu, OscDynamicContext& trace, Pending& pending, bool initial,
                uint32_t position, uint32_t ordinal, uint32_t step, uint32_t waited,
                uint32_t delivered) {
    if (trace.attempted >= trace.capacity || !ordinal || ordinal > 255 ||
        (initial && trace.discarded))
        throw std::logic_error("Unexpected native command");
    const bool recheck = initial && trace.recheck;
    if (recheck && (trace.depth != 1 || step != waited || ordinal != delivered))
        throw std::logic_error("Active command in foreground window");

    auto& attempt = trace.attempts[trace.attempted++];
    attempt = {};
    attempt.ordinal = ordinal;
    attempt.step = step;
    attempt.resumed = !initial;
    attempt.attempted_ns = trace.uptime_ns();
    CommitGate gate{attempt, trace.uptime_ns, &pending, nullptr};
    if (recheck)
        gate.hint = [](void *p, uint32_t k) { return (*static_cast<Pending *>(p))(k); };
    bool committed = gpu.submitGuarded(position, step, &gate);
    attempt.resolved_ns = trace.uptime_ns();
    if (!attempt.encoded_ns || recheck != bool(attempt.rechecked) ||
        committed == bool(attempt.discarded))
        throw std::logic_error("Inconsistent command disposition");
    if (committed) ++trace.committed;
    else ++trace.discarded;
    return committed;
}
} // namespace oscilla::dynamic
#endif
