#pragma once
#if !defined(OS_PROJECT_CREATOR_OWNER) || OS_PROJECT_CREATOR_OWNER != 1 || \
    !defined(OS_PROJECT_CREATOR_ROLLBACK) || OS_PROJECT_CREATOR_ROLLBACK != 1
#error "Only for the isolated creator rollback overlay"
#endif

#include "PrefixBridge.h"
#include <array>
#include <atomic>
#include <memory>

namespace osc::research::custody {

// A distinct, retained owner-side signal for each successful debit. Nothing
// here is a public permit. The issuer must already have authorized the job.
class Permit final {
    friend class History;
    enum class Status { Current, Cancelled, Revoked };
    std::atomic<Status> status_{Status::Current};
    const live::Claim issued_;
    explicit Permit(const live::Claim& issued) noexcept :issued_(issued) {}
public:
    bool current() const noexcept { return status_.load()==Status::Current; }
    [[nodiscard]] bool cancel(OscLiveTicket actual) noexcept;
    void revoke() noexcept { status_.store(Status::Revoked); }
};
using Grant=std::shared_ptr<Permit>;

// One owner control block must keep every plane alive. A trusted host makes
// aliasing shared_ptrs from this same owner, never from a raw address alone.
// No history bytes, token lists, reader references or progress callbacks
// are copied into the observer.
struct Plane {
    std::shared_ptr<const void> data;
    size_t bytes{};
};
struct Presented {
    Grant creator,child;
    std::shared_ptr<const void> owner;
    std::array<Plane,240> planes{};
    OscLiveBinding slot{};
    uint64_t generation{}, serial{};
    uint32_t emitted{};
};

// One empty reader, one in-flight creator, one nested private commit. All
// methods except Permit::cancel run on the existing serial authority lane.
class History final {
    using Snapshot=width::Snapshot;
    enum class State { Empty, Creator, Both, Prepared, Committed, Aborted,
                       Reconcile, Attached, Detached, Quarantine };
    OscPrefixBridge& bridge_;
    State state_=State::Empty;
    bool inDetach_=false;
    Presented kept_{};
    uint64_t row_{}, last_{}, ledger_{}, proposed_{};
    bool fault() noexcept;
    bool valid(const Presented&,const Snapshot&,bool cancelled) noexcept;
    bool committedSlot(const Presented&,const Snapshot&) noexcept;
    bool canRetain(const Presented&,const Snapshot&) noexcept;
public:
    explicit History(OscPrefixBridge& bridge) noexcept :bridge_(bridge) {}
    History(const History&)=delete;
    History& operator=(const History&)=delete;
    [[nodiscard]] bool quarantined() const noexcept { return state_==State::Quarantine; }

    // At successful consume, with the owned gate claim. Fail acquisition
    // without any side effect on the external ledger if issue returns null.
    [[nodiscard]] Grant issue(const live::Claim&) noexcept;
    // Bracket the actual osc_live_publish, leaving the original gate intact.
    [[nodiscard]] bool prepare(const Presented&,const Snapshot&,OscLiveTicket) noexcept;
    [[nodiscard]] bool committed(const Presented&,const Snapshot&) noexcept;
    // Replaces only the explicitly locally cancelled creator's abort call.
    // No generic exception or raw abort can enter the receipt path.
    [[nodiscard]] bool abortCreator(const Presented&,const Snapshot&,OscLiveTicket) noexcept;
    // Only the trusted derived bridge can name its protected receipt type.
    template<typename Receipt>
    [[nodiscard]] Receipt retained(const Presented& v,const Snapshot& s) noexcept {
        if (!canRetain(v,s)) return {};
        const auto& a=kept_.creator->issued_;
        const auto& c=kept_.child->issued_;
        const auto& j=a.grant.approved;
        const auto& h=c.grant.approved;
        return {j.id.reader,j.id.generation,j.id.scope,j.id.lease,j.ledger,
                j.owner,j.request,a.serial,a.assets.prefix,h.owner,h.request,c.serial,h.prompt,
                c.assets.tail,kept_.slot.active,last_};
    }
    // Inside the actual reconciliation callback, before a separate ledger
    // decision. A true result neither produces an Ack nor proves scratch free.
    [[nodiscard]] bool beforeAck(const Presented&,const Snapshot&,const live::Settlement&,
                                 const prefix::Result&,uint64_t proposedLedger) noexcept;
    // After the gate accepted the Ack, while chat is still attached.
    [[nodiscard]] bool settled(const Presented&,const Snapshot&) noexcept;
    // A separate, host-authorized detach. The private debit remains pending.
    [[nodiscard]] bool detach(const Presented&,const Snapshot&,const OscLiveHeld&) noexcept;
    // Mandatory final test inside the host's mayDetach callback.
    [[nodiscard]] bool permitsDetach(const Presented&,const Snapshot&,const width::Identity&,
                                     const OscLiveHeld&,uint32_t mask) noexcept;
};
} // namespace osc::research::custody
