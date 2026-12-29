#pragma once

#include "Evidence.h"
#include "MemoryEnvelope.h"
#include <array>
#include <string_view>

namespace osc::research::cold {

using Text = std::string_view;
using Bytes = std::uint64_t;
constexpr Bytes row = 46080, chat = 2560 * row;
constexpr Bytes maxKV = 2560ULL << 20, processStop = 12ULL << 30;

// A host-owned, locked snapshot for exactly one still-unspent request.
// The ticket identifies one AC slot, including task, arm, order and both builds.
struct Binding {
    Text ticket;
    Bytes device{}, owner{}, request{}, generation{}, ledger{}, lease{};
    Bytes kvLimit{}, processExclusive{}, hostLimit{};
};

struct Request {
    Binding binding{};
    unsigned slot{};
    evidence::Route route{};
    Text host{}, power{}, checkpoint{}, tokenizer{}, execution{}, plan{}, prompt{};
    Bytes ram{}, nowNs{}, allocated{};
    unsigned width{}, group{}, bits{}, reused{};
    OscProjectBudgetInput kv{};
    bool cold{}, forced64{}, authorized{}, serial{}, unspent{}, pressureOK{};
};

// A class is one canonical, disjoint backing envelope. No sums of overlapping
// process counters, sampled peaks or device-wide "free" estimates are accepted.
enum Class : unsigned {
    ShardA, ShardB, Fixed, LoadTemporary, Initialization, RouteScratch,
    OtherHost, ChatScratch, PrivateKV, ChatKV, Classes
};
struct Cost { Bytes backing{}, bytes{}; };
enum class Origin { Unknown, Observation, Scenario };
struct Scenario {
    Binding binding{};
    Bytes issuedNs{}, expiresNs{};
    Origin origin{};
    std::array<Cost, Classes> costs{};
};

// A closed result vocabulary. Even the final case is a hypothetical
// arithmetic comparison. No permission, reservation or executable is returned.
enum class Finding { Invalid, NotBounded, TooSmall, ScenarioOnly };
enum class Reason {
    Request, Scope, Attempt, Stale, Pressure, Geometry, Overlap, Overflow, NoProof,
    BoundBelowObservation, KVLimit, ProcessLimit, HostLimit, Counterfactual
};
struct Review {
    Finding finding = Finding::Invalid;
    Reason reason = Reason::Request;
    Bytes active{}, allocated{}, plannerTail{}, kvRequired{};
    Bytes observation{}, processFloor{}, hostFloor{};
    Bytes model{}, fixed{}, load{}, initialization{}, scratch{}, hostOther{}, chatScratch{};
    Bytes processScenario{}, hostScenario{};
};

[[nodiscard]] Review inspect(const Request&, const Scenario* = nullptr) noexcept;

} // namespace osc::research::cold
