#pragma once
#include <stdint.h>

// Private ABI for one synchronous research call. The callback context
// remains borrowed and each section counts only its own command ring.
typedef struct {
    uint32_t submitted, waited, max_inflight;
} OscWarmSegment;

typedef struct {
    void *receiver;
    uint32_t depth;
    OscWarmSegment initial, resumed;
} OscDynamicContext;
