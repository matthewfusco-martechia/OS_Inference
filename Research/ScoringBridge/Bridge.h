#ifndef ORCHARD269_H
#define ORCHARD269_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LOCAL269 __attribute__((visibility("hidden")))
/* Synchronous borrowed buffers. Never store a pointer past the return. */
LOCAL269 int32_t orchard269_start(void);
LOCAL269 int32_t orchard269_fixture(const uint64_t *, size_t, const uint8_t *, size_t, const uint32_t *, size_t);
LOCAL269 int32_t orchard269_score(const uint64_t *, size_t, const uint8_t *, size_t, const uint32_t *, size_t);
LOCAL269 int32_t orchard269_revoke(void);
LOCAL269 int32_t orchard280_retire(void);
LOCAL269 int32_t orchard280_commit(void);
#undef LOCAL269
#ifdef __cplusplus
}
#endif
#endif
