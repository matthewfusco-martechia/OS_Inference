#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#ifdef OS_PROJECT_COMBINED
#include "OscillaEngine.h"
#endif
#ifdef __cplusplus
extern "C" {
#endif
#ifdef OS_PROJECT_COMBINED
bool osc_probe_resume_project(OscModel *, const OscProjectPrefix *, const char *,
                              size_t, uint32_t, uint32_t, const uint32_t *, size_t,
                              const OscBuffer *, size_t, uint32_t, uint32_t, uint32_t,
                              OscEmit, void *, uint32_t);
#ifdef OS_PROJECT_DYNAMIC
#ifdef OS_PROJECT_WARM
#include "WarmRing.h"
#else
typedef void OscDynamicContext;
#endif
bool osc_probe_dynamic_project(OscModel *, const OscProjectPrefix *, const char *,
                               size_t, uint32_t, uint32_t, const uint32_t *, size_t,
                               const OscBuffer *, size_t, uint32_t, uint32_t, uint32_t,
                               OscEmit, OscDynamicContext *, bool (*)(void *, uint32_t),
                               bool (*)(void *, uint32_t, uint32_t, bool));
#endif
#endif
typedef struct OSProjectFile OSProjectFile;
// The caller chooses a dedicated local directory. Pass only a scope digest,
// never a user-supplied filename. Zero planned bytes opens for reading.
OSProjectFile *os_project_open(const char *folder, const char *scope_hex,
                               uint64_t budget, uint64_t planned);
size_t os_project_size(OSProjectFile *);
bool os_project_read(OSProjectFile *, void *, size_t);
bool os_project_write(OSProjectFile *, const void *, size_t);
// Optional preflight for a host that must reauthorize after a blocking
// flush. Still holds the writer lease and never changes the visible entry.
bool os_project_flush_pending(OSProjectFile *);
// 0 failed before rename, 1 committed, 2 visible but durable sync unconfirmed.
int os_project_publish(OSProjectFile *);
#ifdef OS_ARCHIVE_TEST
void os_project_simulate_failed_dir_sync(void);
#endif
void os_project_close(OSProjectFile *);
// Revoke the platform key while holding this exclusive lease, then close it.
OSProjectFile *os_project_forget(const char *folder, const char *scope_hex);
#ifdef __cplusplus
}
#endif
