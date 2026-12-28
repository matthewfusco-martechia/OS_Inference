#pragma once
#include <stdint.h>

// Private ABI for one synchronous research call. The callback context
// remains borrowed and each section counts only its own command ring.
typedef struct {
    uint32_t submitted, waited, max_inflight;
} OscWarmSegment;

#ifdef OS_PROJECT_VETO
typedef struct {
    uint64_t attempted_ns, encoded_ns, resolved_ns;
    uint32_t ordinal, step, resumed, rechecked, discarded;
} OscVetoStep;
#endif

typedef struct {
    void *receiver;
    uint32_t depth;
    OscWarmSegment initial, resumed;
#ifdef OS_PROJECT_VETO
    // Caller owns the bounded record storage for the whole synchronous call.
    uint64_t (*uptime_ns)(void);
    OscVetoStep *attempts;
    uint32_t capacity, recheck, attempted, discarded, committed;
#endif
} OscDynamicContext;
