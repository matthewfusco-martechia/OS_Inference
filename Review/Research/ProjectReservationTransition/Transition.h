#pragma once
#include "ColdAdmission.h"

namespace osc::research::transition {

using cold::Bytes;
constexpr unsigned layers = 40;

enum class Path { Tight, Stock, AtomicGrowth, SurrenderGrowth, Replace, InPlace };
enum class Finding { Invalid, Unknown, Defer, Requote, Illustration };

// All inputs are inert host assertions. No operation here grants execution.
struct Limits { Bytes kv{}, processExclusive{}, host{}; };
struct Snapshot {
    cold::Binding binding{};
    Bytes now{};
    bool authorized{}, serial{}, pressureOK{};
    bool prefixVerified{}, surrendered{};
};
struct Comparison {
    Finding finding = Finding::Invalid;
    unsigned pitch{};
    Bytes kv{}, process{}, host{};
    Bytes retained{}, oldAtPeak{};
};

// In this synthetic model a layer owns six distinct planes, identified by
// allocation request + layer within the bound device/owner/lease/generation.
// Receipt is the *host's* final release acknowledgement, not a caller hint.
struct Release {
    cold::Binding allocation{};
    unsigned layer{}, planeMask{}, verifiedCopyRows{};
    bool drained{}, noAliases{}, relinquished{};
};

// A single serialized one-shot plus at most one continuation. No allocator,
// model, production callback, live permission, or host lock is provided.
class Trial final {
public:
    Trial(const cold::Request&, const cold::Scenario&, Limits) noexcept;
    Trial(const Trial&) = delete;
    Trial& operator=(const Trial&) = delete;

    // A changed choice at begin() burns the quote without making a reservation.
    Comparison compare(const Snapshot&, Path) noexcept;
    Finding begin(const Snapshot&, Path actual, unsigned actualPitch) noexcept;
    bool stage(const Snapshot&, unsigned layer) noexcept;
    bool release(const Snapshot&, Release) noexcept;
    bool publish(const Snapshot&) noexcept;
    bool retire(const Snapshot&) noexcept; // relinquish all results; still charged until released
    void cancel() noexcept;  // trusted lane owner only; no release credit

    Bytes owned() const noexcept;
    Bytes chargedKV() const noexcept; // protected chat + pending envelope or still-owned state
    bool priorIntact() const noexcept;
    bool finished() const noexcept;
    bool authority() const noexcept { return false; }

private:
    enum class Phase { Empty, Ready, Staging, Published, Cancelled, Retiring };
    Phase phase_ = Phase::Empty;
    Finding setup_ = Finding::Invalid;
    cold::Binding owner_{};
    Limits limits_{};
    Memory memory_{};
    Bytes scratch_{}, expiry_{}, clock_{}, floor_{};
    unsigned n_{}, pitch_{}, next_{};
    Bytes first_{}, second_{}; // live layer masks
    bool quoted_{}, continuation_{}, lost_{};
    Path path_ = Path::Stock;
    Comparison choice_{};
    bool valid(const Snapshot&, bool cleanup = false) noexcept;
    bool options(const Snapshot&, Path) const noexcept;
};

} // namespace osc::research::transition
