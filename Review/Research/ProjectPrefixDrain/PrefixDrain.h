#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OscProjectPrefix OscProjectPrefix;
typedef struct OscModel OscModel;
typedef struct OscPrefixWatch OscPrefixWatch;
typedef struct OscPrefixBorrow OscPrefixBorrow;

// One immutable key per *attempt*. No task text, scope strings or addresses.
typedef struct {
    uint64_t reader, generation, scope, serial, prefix, bytes;
} OscPrefixKey;
typedef struct {
    uint64_t opened, live, wrapped, callbacks, failed;
} OscPrefixHandles;
typedef struct {
    OscPrefixKey key;
    OscPrefixHandles mlx, metal;
    uint64_t bytes, errors;
    uint32_t started, mapped, detached, createFailed;
    uint32_t unmapAttempts, unmapped, taken;
    int32_t mapError, unmapError;
} OscPrefixRecord;
typedef struct {
    uint64_t unclaimed, failed, unresolved;
} OscPrefixLosses;
enum {
    OSC_PREFIX_INVALID=0, OSC_PREFIX_PENDING=1, OSC_PREFIX_FAILED=2,
    OSC_PREFIX_RELEASED=3, OSC_PREFIX_ALREADY=4
};

// One owned watcher. Dropping it is not an unmap and cannot cause one.
// Acquisition, release of the watcher itself and the host's lookups serialize.
OscPrefixWatch *osc_prefix_watch(OscPrefixKey);
void osc_prefix_unwatch(OscPrefixWatch *);
int osc_prefix_inspect(const OscPrefixWatch *, OscPrefixKey, OscPrefixRecord *);
// At most one clean unmap observation. Never an admission or settlement.
int osc_prefix_take(OscPrefixWatch *, OscPrefixKey, OscPrefixRecord *);
OscPrefixLosses osc_prefix_losses(void);

OscProjectPrefix *osc_prefix_create_observed(const OscModel *, const char *,
    const uint32_t *ids, size_t count, uint32_t width, OscPrefixWatch *, OscPrefixKey);
OscPrefixBorrow *osc_prefix_borrow_mlx(const OscProjectPrefix *, const char *scope,
                                       size_t plane, const void *actual);
void osc_prefix_wrapped(OscPrefixBorrow *, bool success);
void osc_prefix_return_mlx(OscPrefixBorrow *);
// Called once per owned token at final destruction, never on logical detach.
void osc_prefix_dispose(OscPrefixBorrow *);

#ifdef __cplusplus
}
#include <memory>

namespace osc::drain {
struct State;
class Owner {
    std::shared_ptr<State> state_;
public:
    Owner(OscPrefixWatch *, OscPrefixKey);
    Owner(const Owner&)=delete;
    Owner(Owner&&) noexcept = default;
    ~Owner();
    void plan(size_t bytes);
    void mapped(void *address) noexcept;
    void mapFailed(int error) noexcept;
    OscPrefixBorrow *borrow(bool metal,const void *data,size_t bytes) const noexcept;
};

// Metal's escaping block captures only this reference-counted token.
// Neither the observer handle nor the model/prefix pointer escapes.
std::shared_ptr<OscPrefixBorrow> metal(const OscProjectPrefix *, size_t plane,
                                       const void *address, size_t bytes);
void returned(OscPrefixBorrow *, const void *address,size_t bytes) noexcept;
} // namespace osc::drain
#endif
