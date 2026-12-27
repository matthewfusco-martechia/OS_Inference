#include "OscillaProjectBudget.h"

namespace {
constexpr uint64_t row = 40 * 8 * 2 * (64 + 4 + 4);
constexpr uint32_t context = 131072, step = 2048;

// All row counts have already been bounded by context.
uint64_t allocation(uint32_t rows, uint32_t alignment) {
    return uint64_t((rows + alignment - 1) / alignment) * alignment * row;
}
bool add(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > UINT64_MAX - a) return false;
    out = a + b;
    return true;
}
} // namespace

bool osc_project_budget(const OscProjectBudgetInput *request, OscProjectBudget *result) {
    if (!result) return false;
    *result = {};
    if (!request) return false;
    const auto& r = *request;
    const uint32_t n = r.prompt_tokens, page = r.page_bytes;
    if (!r.ceiling_bytes || r.chat_reserve_bytes > r.ceiling_bytes ||
        (page != 4096 && page != 8192 && page != 16384) || !n || n >= context ||
        r.output_limit > context - n || (!r.output_limit && r.work != OSC_KV_RESTORE) ||
        r.shared_rows >= n || r.candidate_rows >= n) return false;

    const uint32_t positions = n - 1;
    if (n <= step) {
        if (r.shared_rows || r.candidate_rows) return false;
    } else {
        const uint32_t pieces = (positions + step - 1) / step;
        const uint32_t width = (positions + pieces - 1) / pieces;
        if (r.shared_rows % width || r.candidate_rows % width) return false;
    }
    // Every scale plane stores four bytes per head and row across eight heads.
    const uint32_t prefixAlign = page / (8 * 4);
    OscProjectBudget next{};
    switch (r.work) {
    case OSC_KV_RUN:
        if (r.candidate_rows || allocation(r.shared_rows, prefixAlign) > r.held_prefix_bytes)
            return false;
        break;
    case OSC_KV_CREATE:
        if (!r.candidate_rows || r.candidate_rows != r.shared_rows) return false;
        next.chunk_bytes = step * row;
        break;
    case OSC_KV_RESTORE:
        if (!r.candidate_rows || r.shared_rows > r.candidate_rows) return false;
        break;
    case OSC_KV_CHAT:
        if (n > step || r.output_limit > 256) return false;
        break;
    default:
        return false;
    }
    next.candidate_bytes = allocation(r.candidate_rows, prefixAlign);
    if (r.output_limit)
        next.tail_bytes = allocation(n + r.output_limit - r.shared_rows, 512);
    // ProjectReader releases the temporary chunk before creating its tail.
    const auto temporary = next.chunk_bytes > next.tail_bytes ? next.chunk_bytes : next.tail_bytes;
    const auto reserve = r.work == OSC_KV_CHAT ? 0 : r.chat_reserve_bytes;
    if (!add(r.held_prefix_bytes, r.held_private_bytes, next.held_bytes) ||
        !add(next.held_bytes, r.in_flight_bytes, next.held_bytes) ||
        !add(next.candidate_bytes, temporary, next.extra_bytes) ||
        !add(next.held_bytes, next.extra_bytes, next.peak_bytes) ||
        !add(next.peak_bytes, reserve, next.required_bytes)) return false;
    *result = next;
    return next.required_bytes <= r.ceiling_bytes;
}
