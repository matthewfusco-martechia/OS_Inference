#pragma once

#include <stddef.h>
#include "OscillaProjectBudget.h"

// Research host ABI. The handle is an in-process object owned for the
// entire lifetime of one authenticated reader. It is never a wire token.
#ifdef __cplusplus
extern "C" {
#endif

typedef struct OscLiveGate OscLiveGate;
typedef struct {
    uint64_t id, bytes;
    uint32_t active, capacity, shared;
} OscLiveBinding;
typedef struct {
    OscLiveBinding prefix, a, b, chat;
} OscLiveHeld;
typedef struct {
    OscLiveHeld held;
    OscProjectBudgetInput input;
    OscProjectBudget budget;
    uint32_t slot;
} OscLiveRequest;
typedef struct {
    uint64_t serial, prefix, tail, reader, generation, scope;
} OscLiveTicket;

enum {
    OSC_LIVE_DENY = 0, OSC_LIVE_DEFER = 1, OSC_LIVE_BEGIN = 2,
    OSC_LIVE_A = 1, OSC_LIVE_B = 2, OSC_LIVE_CHAT = 4, OSC_LIVE_PREFIX = 8
};

// Bind a separately authorized, capacity-backed reader before model initialization.
bool osc_live_bind(OscLiveGate *, uint64_t rowBytes, uint64_t ceilingKV, uint32_t page);
// Called after a successful reader KV preflight, before any candidate allocation.
// ids is a synchronous borrow of the caller's actual prompt, never retained.
int osc_live_begin(OscLiveGate *, const OscLiveRequest *, const uint32_t *ids,
                   size_t count, OscLiveTicket *);
bool osc_live_current(OscLiveGate *, OscLiveTicket);
bool osc_live_publish(OscLiveGate *, OscLiveTicket, const OscLiveHeld *next);
bool osc_live_abort(OscLiveGate *, OscLiveTicket);
bool osc_live_detach(OscLiveGate *, const OscLiveHeld *before, uint32_t mask);
void osc_live_revoke(OscLiveGate *);

#ifdef __cplusplus
}
#include "WidthAdmission.h"

namespace osc::research::live {
using namespace osc::research::width;

// All interfaces run on the same serialized host device lane as ProjectReader.
// No reentry. Grant/charge storage supplied by the host is borrowed only until
// the next host method. Identity labels are static immutable source constants.
struct Assets {
    uint64_t flight{}, prefix{}, tail{};
};
struct Evidence {
    Snapshot state{};
    Call call{};
    Assets assets{};
};
struct Claim {
    Grant grant{};
    Assets assets{};
    uint64_t serial{}, expires{}, kv{}, total{};
    uint32_t active{}; // private rows at commit, zero on abort/unpublished
};
struct Settlement {
    // No backing credit until the host confirms this exact transition. Claims
    // carry original reservation IDs even after their jobs have been aborted.
    uint64_t serial{}, ledger{}, pendingBytes{};
    OscLiveHeld before{}, after{};
    Claim outer{}, child{};
};
struct Ack {
    uint64_t reader{}, generation{}, serial{}, ledger{}, pendingBytes{};
};

class Authority {
public:
    virtual ~Authority() = default;
    // The cold load, model and initialization must already have independent,
    // disjoint host reservations. Never authorize from observed peaks.
    virtual bool holdsReader(const Snapshot& empty) noexcept = 0;
    // Resolve the actual prompt to trusted credentials, never labels provided
    // by a client. Read twice under the device ledger lock. No charge yet.
    virtual bool observe(const OscLiveRequest&, const uint32_t *ids,
                         bool consuming, Evidence&) noexcept = 0;
    // Atomic, conditional debit of this same evidence, including any parent
    // reserve transfer. False must have no side effects.
    virtual bool acquire(const Claim&, const Evidence&, const Result&) noexcept = 0;
    // Return zero on cancellation, revocation, loss of lease/reservation or
    // inability to validate. Otherwise return current monotonic nanoseconds.
    virtual uint64_t current(const Claim&) noexcept = 0;
    virtual bool mayDetach(const Identity&, const OscLiveHeld&, uint32_t mask) noexcept = 0;
    // Return a matching ack only after retiring the removed backings and
    // unsettled scratch, preserving every still-attached allocation.
    virtual Ack settle(const Identity&, const Settlement&) noexcept = 0;
};

class Gate {
public:
    // Bind at initial empty ownership only. IDs are never recycled.
    Gate(Authority&, const Snapshot& empty) noexcept;
    Gate(const Gate&)=delete;
    Gate& operator=(const Gate&)=delete;
    bool bind(uint64_t rowBytes,uint64_t ceilingKV,uint32_t page) noexcept;
    int begin(const OscLiveRequest&, const uint32_t*, size_t, OscLiveTicket&) noexcept;
    bool current(OscLiveTicket) noexcept;
    bool publish(OscLiveTicket, const OscLiveHeld&) noexcept;
    bool abort(OscLiveTicket) noexcept;
    bool detach(const OscLiveHeld&, uint32_t) noexcept;
    // Also callable at a clean idle boundary before disposing of the owner.
    bool settle() noexcept;
    void revoke() noexcept;
    const Settlement& pending() const noexcept { return transition_; }
private:
    bool change() noexcept;
    bool matches(OscLiveTicket) const noexcept;
    bool finish(uint32_t active, const OscLiveHeld&) noexcept;
    Authority& host_;
    Snapshot bound_;
    Settlement transition_{};
    OscLiveHeld attached_{};
    uint64_t serial_{}, lastNow_{}, lastLedger_{}, highAsset_{}, publicRevision_{};
    std::array<uint64_t,3> spent_{};
    std::array<OscMetricCharge,OSC_METRIC_MAX_CHARGES> outerCharges_{};
    size_t outerCount_{};
    unsigned depth_{}, invalid_{};
    bool ready_{}, revoked_{}, failed_{};
};
} // namespace osc::research::live

struct OscLiveGate final : osc::research::live::Gate {
    using Gate::Gate;
};
#endif
