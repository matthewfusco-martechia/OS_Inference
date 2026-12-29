#pragma once
#include "LiveAdmission.h"
#include "PrefixDrain.h"
#include <memory>
#include <mutex>

namespace osc::research::prefix {
using width::Identity;
using width::Snapshot;

// Host-only, never wire credentials. The registry makes and retains the
// exact same observer issued to the authorized allocation site.
struct Registration {
    OscPrefixKey key{};
    std::shared_ptr<OscPrefixWatch> witness{};
};

// Immutable token of the closed transition. The original map's create
// serial is distinct from the serial of a later background release.
struct Window {
    OscPrefixKey key{};
    uint64_t ledger{}, transition{};
};

enum class State { Invalid, Waiting, Retired, Duplicate, Quarantined };
struct Result {
    State state{State::Invalid};
    uint64_t retiredPrefix{};  // Nonzero only for the one winning collect.
    uint64_t pendingKV{};      // Uncredited part of the original transition.
    uint64_t attachedKV{};     // Independent chat still owned by the reader.
};
struct Fallback {
    width::Status status{width::Status::Invalid}; // only Invalid, Unknown or KVShort
    OscProjectBudgetInput input{};
    OscProjectBudget budget{};
};

// Only the trusted host's actual settlement callback can supply this
// non-copyable view. A pending snapshot alone is ambiguous during CREATE.
class SettlementSource : public live::Authority {
public:
    class Notice {
        friend class SettlementSource;
        Notice(const SettlementSource& s,const Identity& i,const live::Settlement& p)
            :source(s),identity(i),change(p) {}
    public:
        Notice(const Notice&)=delete;
        const SettlementSource& source;
        const Identity& identity;
        const live::Settlement& change;
    };
    SettlementSource()=default;
    SettlementSource(const SettlementSource&)=delete;
protected:
    virtual void onRetirement(const Notice&) noexcept=0;
    virtual live::Ack onSettlement(const Identity&,const live::Settlement&) noexcept=0;
private:
    friend class Registry;
    bool bound_=false;
    live::Ack settle(const Identity&,const live::Settlement&) noexcept final;
};

// Exactly one non-copyable registry per trusted Gate, from its initial
// empty snapshot. Neither grants work nor implements Authority::settle.
class Registry final {
public:
    Registry(SettlementSource&,live::Gate&, const Snapshot& empty) noexcept;
    Registry(const Registry&)=delete;
    Registry& operator=(const Registry&)=delete;

    // The next three calls are serialized with the gate, on its owner lane.
    // open runs after the real begin and before allocating the candidate.
    [[nodiscard]] Registration open(Snapshot authorized) noexcept;
    // Always enter optional host settlement through this synchronous frame.
    // Direct Gate or base Authority calls cannot deliver a Notice.
    [[nodiscard]] bool present() noexcept;
    // Only from Authority::settle, after all active work has ended.
    [[nodiscard]] Window close(const SettlementSource::Notice&,uint64_t ledger) noexcept;

    // These may race. Supply the current trusted identity and ledger from
    // the host, never cached approval supplied by the request.
    [[nodiscard]] Result collect(const Identity&,uint64_t ledger,Window) noexcept;
    [[nodiscard]] State cancel(const Identity&,OscPrefixKey) noexcept;
    // Hypothetical unshared 32K request, even when blocked or quarantined.
    [[nodiscard]] Fallback fallback(const Identity&,uint64_t ledger,Window) noexcept;
private:
    friend class SettlementSource;
    bool independent(const live::Settlement&) noexcept;
    bool matches(const Identity&,uint64_t,Window) const noexcept;
    const SettlementSource& source_;
    live::Gate& gate_;
    bool connected_=false;
    Snapshot root_;
    std::mutex mutex_;
    Registration live_{};
    Window window_{};
    OscLiveHeld initial_{};
    uint64_t issued_{}, extra_{}, pending_{}, attached_{}, high_{}, revision_{};
    enum class Phase { Empty, Tracking, Waiting, Retired, Quarantined };
    Phase phase_{Phase::Empty};
};
} // namespace osc::research::prefix
