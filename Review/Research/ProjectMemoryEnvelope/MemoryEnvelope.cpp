#include "MemoryEnvelope.h"

namespace osc::research {

Estimate estimate(const OscProjectBudgetInput& request, Memory memory, uint64_t addedScratch) noexcept {
    if (!memory.ceiling || !memory.residentNonKV) return {};

    Estimate result;
    const bool kvFits = osc_project_budget(&request, &result.kv);
    if (!result.kv.required_bytes) return {};

    // The planner already accounts for all held and in-flight KV, staging
    // lifetimes and the reserve applicable to this particular request.
    result.required = result.kv.required_bytes;
    const auto add = [&](uint64_t bytes) {
        if (bytes > UINT64_MAX - result.required) return false;
        result.required += bytes;
        return true;
    };
    if (!add(memory.residentNonKV) || !add(memory.otherReserved) || !add(addedScratch)) return {};
    result.admission = kvFits && result.required <= memory.ceiling ? Admission::Run : Admission::Defer;
    return result;
}

}  // namespace osc::research
