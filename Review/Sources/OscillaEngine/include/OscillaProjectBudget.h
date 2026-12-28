#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Optional admission estimate for the Qwen3-14B affine4 research reader.
// The host budgets weights, allocator caches, archive I/O and scratch separately.
typedef enum {
    OSC_KV_RUN,       // existing prefix or a fully private prompt
    OSC_KV_CREATE,    // publish a new prefix, then evaluate its private suffix
    OSC_KV_RESTORE,   // map the entire authorized prefix, even on a partial hit
    OSC_KV_CHAT       // one private foreground turn, allowed to spend the reserve
} OscProjectWork;

typedef struct {
    uint64_t ceiling_bytes, chat_reserve_bytes;
    // Count every retained allocation, including a stale prefix, previous
    // state of the slot being replaced, and any prior chat in that slot.
    uint64_t held_prefix_bytes, held_private_bytes;
    // Sum the outstanding extra_bytes of paused work, excluding held bytes.
    uint64_t in_flight_bytes;
    uint32_t page_bytes; // the mapping's actual page size, 4, 8 or 16 KiB
    uint32_t prompt_tokens, output_limit;
    // Already checked against the actual IDs and authorized cap by the host.
    // Both counts refer to complete balanced chunks. On creation they match.
    // Restore with output_limit == 0 checks the mapping alone before loading.
    uint32_t shared_rows, candidate_rows;
    OscProjectWork work;
} OscProjectBudgetInput;

typedef struct {
    uint64_t held_bytes;  // includes other in-flight work
    uint64_t candidate_bytes, chunk_bytes, tail_bytes;
    uint64_t extra_bytes; // candidate plus larger of temporary chunk and tail
    uint64_t peak_bytes;  // held plus extra, before replacing any slot
    uint64_t required_bytes; // peak plus the applicable reserve
} OscProjectBudget;

// Allocate only on true. False with nonzero required_bytes means defer.
// Invalid input or overflow returns false with a zeroed result. The caller
// serializes admission and keeps the reservation until commit or abort.
bool osc_project_budget(const OscProjectBudgetInput *request, OscProjectBudget *result);

#ifdef __cplusplus
}
#endif
