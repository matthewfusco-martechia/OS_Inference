#pragma once

#include "OscillaProjectBudget.h"

namespace osc::research {

enum class Admission { Run, Defer, Invalid };

// One simultaneous device budget, in bytes. The three non-KV charges
// (residentNonKV, otherReserved, addedScratch) must be disjoint.
struct Memory {
    uint64_t ceiling = 0;
    uint64_t residentNonKV = 0;  // includes every resident model
    uint64_t otherReserved = 0;  // includes scratch retained by paused work
};

struct Estimate {
    Admission admission = Admission::Invalid;
    OscProjectBudget kv{};
    uint64_t required = 0;
};

// A pure estimate. The host must serialize reservations and validate authority.
// Defer preserves both requirements. Invalid returns zero sizes.
[[nodiscard]] Estimate estimate(const OscProjectBudgetInput&, Memory, uint64_t addedScratch) noexcept;

}  // namespace osc::research
