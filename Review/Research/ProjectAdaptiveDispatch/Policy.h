#pragma once
#include "AdmissionMetrics.h"
#include "Evidence.h"

// Research replay only. None of these results grants permission to run an engine.
namespace osc::research::adaptive {
using Text = std::string_view;

enum class Disposition { Denied, ExistingPolicy, Defer, Compare };
enum class Cause {
    Authority, UnknownDevice, MissingFallback, Scope, Pressure, Model, Request,
    Original, Alternative, NoEvidence, Unconfirmed, Ledger, Invalid,
    KvLimit, TotalLimit, SampleLimit, InsufficientBound, PairedReplay
};

struct Environment {
    Text host{}, power{}, checkpoint{}, tokenizer{}, execution{}, plan{}, prompt{};
    uint64_t ramBytes = 0;
    uint32_t chunkWidth = 0, reused = 0;
    // The host owns identity validation. A declaration cannot qualify a release.
    bool authorized = false, serialized = false, fallbackChecked = false;
    bool offlineReplay = false, thermalOK = false, pressureOK = false;
    bool loaded = false, greedyForced64 = false;
};

struct Variant {
    evidence::Route build{};
    uint64_t id = 0, allocatedKV = 0;
    const OscMetricBounds* bounds = nullptr;
    // Trusted request/route metadata resolved with the reservation, independently
    // from the input to dispatch. Never read from a prompt or model.
    Text reservedPrompt{}, reservedConfig{};
};

struct Request {
    Environment env{};
    // The project planner's existing decision is the starting point. Use one
    // serialized state for the two hypothetical mutually exclusive routes.
    OscMetricCall live{};
    Variant original{}, alternative{};
};

struct Limits {
    OscMetricStatus status = OSC_METRIC_MISSING;
    uint64_t extraKV = 0, kv = 0, total = 0;
    uint64_t process = 0; // excludes unrelated work and future chat headroom
};

struct Decision {
    Disposition action = Disposition::Denied;
    Cause cause = Cause::Authority;
    Limits original{}, alternative{};
    // Non-owning pointer to a static, research-only record on Compare.
    const evidence::Profile* evidence = nullptr;
};

[[nodiscard]] Decision advise(const Request&) noexcept;

struct Execution {
    OscMetricKey key{};
    evidence::Route build{};
    Text prompt{}, predictions{}, marker{};
    uint64_t allocatedKV = 0;
    uint32_t reused = 0, predicted = 0;
    // Same monotonic domain. Both leases must still hold at dispatch.
    uint64_t admittedNs = 0, startNs = 0, firstNs = 0;
};

// Link a host-recorded observation to the held snapshot. This checks path and
// ID identity only. Score and active-cache verification remain separate.
enum class Arm { Original, Alternative };
struct Match {
    bool consistent = false;
    uint64_t firstWaitNs = 0;
};
[[nodiscard]] Match audit(const Request&, Arm, const Execution&) noexcept;
} // namespace osc::research::adaptive
