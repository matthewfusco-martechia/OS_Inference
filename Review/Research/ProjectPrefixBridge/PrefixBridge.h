#pragma once
#include "LiveAdmission.h"
#include "PrefixDrain.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct OscPrefixBridge OscPrefixBridge;

// Serial, process-local owner calls. Never pass a cursor to an untrusted client.
// PRESENT observes a detach, POLL consumes an unmap, PROOF requests an
// independent host reconciliation. None authorizes a generation.
enum {
    OSC_BRIDGE_INVALID=0, OSC_BRIDGE_CLEAR=1, OSC_BRIDGE_HELD=2,
    OSC_BRIDGE_POLL=3, OSC_BRIDGE_PROOF=4, OSC_BRIDGE_STOPPED=5
};
typedef struct {
    uint64_t lane, reader, generation, scope, ledger, transition;
    uint32_t phase;
} OscBridgeCursor;
typedef struct {
    OscBridgeCursor cursor;
    // gatePending is still charged. observedPrefix is nonzero only on the
    // one call that collected evidence. No report is a transferable credit.
    uint64_t gatePending, observedPrefix, otherPending, attachedChat;
    uint64_t privateFallbackRequired; // 0 unavailable, else KV only
    uint32_t kvShort, status;
} OscBridgeReport;

OscLiveGate *osc_prefix_bridge_gate(OscPrefixBridge *);
bool osc_prefix_bridge_clear(OscPrefixBridge *, OscLiveGate *);
OscProjectPrefix *osc_prefix_bridge_create(OscPrefixBridge *, OscLiveGate *, OscLiveTicket,
    const OscModel *, const char *scope, const uint32_t *ids, size_t count, uint32_t width);
// At a reader boundary. A null cursor presents the current transition or
// returns an already-issued cursor without advancing it. A non-null cursor
// advances exactly one phase. Poll again only if the same cursor is returned.
bool osc_prefix_bridge_progress(OscPrefixBridge *, OscLiveGate *, const OscLiveHeld *actual,
                               const OscBridgeCursor *, OscBridgeReport *);
// Permanent tracking cancellation. A normal generation abort still follows
// osc_live_abort and may produce a witness for an unpublished candidate.
bool osc_prefix_bridge_stop(OscPrefixBridge *, OscLiveGate *);

#ifdef __cplusplus
}
#include "PrefixRegistry.h"

// The trusted host derives this class. It must own a distinct bridge per
// authorized reader, from construction through teardown. Implement the
// existing live::Authority checks and these additional ledger operations.
// All methods are synchronous under one non-reentrant serial host lane.
struct OscPrefixBridge : private osc::research::prefix::SettlementSource {
    using Snapshot = osc::research::width::Snapshot;
    using Identity = osc::research::width::Identity;
    using Claim = osc::research::live::Claim;
    using Change = osc::research::live::Settlement;
    using Ack = osc::research::live::Ack;
    using Observation = osc::research::prefix::Result;

    explicit OscPrefixBridge(const Snapshot&) noexcept;
    OscPrefixBridge(const OscPrefixBridge&)=delete;
    OscLiveGate *gate() noexcept { return &gate_; }
    bool clear() const noexcept;
    OscProjectPrefix *create(OscLiveTicket,const OscModel *,const char *,const uint32_t *,
                             size_t,uint32_t) noexcept;
    bool progress(OscLiveHeld,const OscBridgeCursor *,OscBridgeReport&) noexcept;
    bool stop() noexcept;

protected:
    // Confirm current authority, generation, layout, ledger and model lease.
    // Snapshot labels are borrowed only up to the next host call.
    virtual bool snapshot(Snapshot&) noexcept=0;
    // Confirm the exact model, canonical scope and authorized public prefix
    // against the existing request, never a prompt-supplied grant.
    virtual bool permitsMapping(const Claim&,const OscModel *,const char *,
                                const uint32_t *,size_t,uint32_t) noexcept=0;
    // Fresh, conditional and all-or-nothing. A zero Ack certifies no side
    // effect. Check private, flight, allocator and scratch releases separately.
    // The third argument is zero except after a successful registry take.
    virtual Ack reconcile(const Identity&,const Change&,const Observation&) noexcept=0;

private:
    using Window=osc::research::prefix::Window;
    void onRetirement(const Notice&) noexcept final;
    Ack onSettlement(const Identity&,const Change&) noexcept final;
    bool valid(Snapshot&) noexcept;
    void shutdown() noexcept;
    OscBridgeCursor cursor() const noexcept;

    Snapshot root_;
    OscLiveGate gate_;
    osc::research::prefix::Registry registry_;
    OscPrefixKey key_{};
    Window window_{};
    Observation proof_{};
    OscLiveHeld settled_{};
    uint64_t lane_{},lastNs_{},revision_{};
    bool inside_{},stopped_{},fault_{};
};
#endif
