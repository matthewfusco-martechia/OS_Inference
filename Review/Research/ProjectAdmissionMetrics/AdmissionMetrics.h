#pragma once

#include "OscillaProjectBudget.h"
#include <stddef.h>

// Research-only, in-process shadow observation. All IDs and proof of zero
// charges come from the trusted owner of a serialized device ledger.
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t device, reader, profile, lease, generation, ledger, request, route;
} OscMetricKey;

typedef struct {
    OscMetricKey key;
    uint64_t nowNs, ceiling;
    OscProjectBudgetInput input;
    OscProjectBudget observed;
    uint32_t accepted;
} OscMetricCall;

enum {
    OSC_METRIC_MODEL      = 1u << 0, // page-rounded model mappings, counted once
    OSC_METRIC_FIXED      = 1u << 1, // remaining non-KV resident allowance
    OSC_METRIC_OTHER      = 1u << 2, // other simultaneous scratch reservations
    OSC_METRIC_PAUSED     = 1u << 3, // unpublished jobs' non-KV scratch
    OSC_METRIC_FOREGROUND = 1u << 4, // scratch protected for a future foreground job
    OSC_METRIC_ROUTE      = 1u << 5, // proposed route's additional scratch
    OSC_METRIC_PREFIX     = 1u << 6, // KV ledger reconciliation only
    OSC_METRIC_PRIVATE    = 1u << 7,
    OSC_METRIC_FLIGHT     = 1u << 8,
    OSC_METRIC_ALL        = (1u << 9) - 1,
    OSC_METRIC_MAX_CHARGES = 64
};

typedef struct {
    uint64_t id, bytes; // canonical backing/reservation ID, never a pointer
    uint32_t kind;      // one class per nonzero charge
} OscMetricCharge;

typedef struct {
    OscMetricKey key;
    uint64_t issuedNs, expiresNs, ceiling;
    OscProjectBudgetInput input;
    const OscMetricCharge *charges; // borrowed only for this call
    size_t count;
    uint32_t verifiedZero; // explicit proof for each empty class
} OscMetricBounds;

typedef enum {
    OSC_METRIC_MISSING = 0, OSC_METRIC_MISMATCH, OSC_METRIC_STALE,
    OSC_METRIC_INCOMPLETE, OSC_METRIC_OVERLAP, OSC_METRIC_DRIFT,
    OSC_METRIC_INVALID, OSC_METRIC_CONFIRMED
} OscMetricStatus;

typedef struct {
    OscMetricStatus status;
    uint32_t run;
    uint64_t ceiling, residentNonKV, otherReserved, addedScratch, required;
    OscProjectBudget kv;
} OscMetricResult;

OscMetricResult osc_observe_memory(const OscMetricCall *live, const OscMetricBounds *bounds);

#ifdef __cplusplus
}

#include "MemoryEnvelope.h"

namespace osc::research {
struct Observation {
    OscMetricStatus status = OSC_METRIC_MISSING;
    Memory memory{};
    uint64_t addedScratch = 0;
    Estimate estimate{};
};

// A confirmed observation can still yield Admission::Defer.
[[nodiscard]] Observation observeMemory(const OscMetricCall& live, const OscMetricBounds* bounds) noexcept;
}  // namespace osc::research
#endif
