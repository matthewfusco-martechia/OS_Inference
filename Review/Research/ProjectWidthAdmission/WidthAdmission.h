#pragma once

#include "AdmissionMetrics.h"
#include <array>
#include <optional>
#include <string_view>

namespace osc::research::width {

// Compiled route identifiers, never supplied by a prompt. A trusted host
// resolves all opaque IDs and attests the physical six-plane layout.
constexpr std::string_view original =
    "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1";
constexpr std::string_view narrow =
    "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-k32v64-shared-v1";
constexpr std::string_view combined =
    "ce2eb9c0aa392b456b92b111fb745ae0ed9c134b878378560a59f1dfe2f29d7c";
constexpr std::string_view sharedKeys =
    "cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1";
constexpr std::string_view receiver =
    "01db7d9cdaa3f29243a66cac0973d48a26e60f163683504e58665ab27892bc38";

struct Identity {
    uint64_t device{}, reader{}, profile{}, lease{}, generation{}, scope{}, checkpoint{}, binary{};
    std::string_view execution{}, source{};
};
struct Layout {
    uint32_t page{}, layers{}, heads{}, dimension{}, bits{}, keyGroup{}, valueGroup{}, bytesPerRow{};
    std::array<uint32_t,6> plane{};  // physical bytes per head per row
};
struct Job {
    Identity id{};
    uint64_t ledger{}, request{}, route{}, owner{}, prompt{};
    uint32_t slot{}, tokens{}, limit{};
    OscProjectWork work{};
    // Nonzero only after a verified full public match or authorized creation.
    uint64_t publicRevision{};
    uint32_t sharedRows{};
};
struct Grant {
    Job approved{};
    uint64_t issuedNs{}, expiresNs{};
    bool authorized{};
};
struct Public {
    Identity id{};
    uint64_t backing{}, revision{}, bytes{};
    uint32_t active{}, capacity{};
    bool sealed{};
};
struct Private {
    Identity id{};
    uint64_t backing{}, owner{}, bytes{}, publicRevision{};
    uint32_t tokens{}, limit{}, emitted{}, sharedRows{}, capacity{};
};
struct Paused {
    Job current{};
    Grant parent{};
    uint64_t reservation{}, extraBytes{};
};
struct Snapshot {
    Identity current{};
    Layout layout{};
    uint64_t ledger{}, nowNs{}, ceilingKV{}, ceilingTotal{};
    bool serial{};
    std::array<uint64_t,3> owners{};
    std::optional<Public> mapping;
    std::array<std::optional<Private>,3> slots{};
    std::optional<Paused> paused;
};
struct Call {
    Job job{};
    Grant grant{};
    const OscMetricBounds* bounds{}; // optional host proof, borrowed synchronously
    std::optional<Job> reservedFor{}; // independent binding from the reservation
};

enum class Status { Invalid, KVShort, Unknown, TotalShort, WithinBounds };
struct Result {
    Status status = Status::Invalid;
    OscMetricStatus proof = OSC_METRIC_MISSING;
    OscProjectBudgetInput input{};
    OscProjectBudget kv{};
    uint64_t rowBytes{}, activeHeldRows{}, storedHeldRows{}, replacingBytes{}, requiredTotal{};
};

// Shadow checks only. Solely the serialized owner authenticates grants, reserves
// disjoint resources, revalidates expiry/cancellation and executes or aborts.
[[nodiscard]] Result inspect(const Snapshot&, const Call&) noexcept;

// Cross-width comparison is restricted to independent, empty-reader private
// requests. No mutable state, prefix, ticket or memory credit is transferable.
struct Comparison {
    Result fallback{}, candidate{};
    bool comparable{};
};
[[nodiscard]] Comparison compareFresh(const Snapshot&, const Call&,
                                      const Snapshot&, const Call&) noexcept;
} // namespace osc::research::width
