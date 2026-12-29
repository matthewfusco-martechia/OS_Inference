#pragma once
#include "OscillaEngine.h"
#include "PrefixBridge.h"
#ifdef __cplusplus
extern "C" {
#endif

// Exactly one synthetic, ultimately unpublished CREATE per process.
OscProjectPrefix *joint_create(void);
bool joint_verify(size_t plane,const void *data,size_t bytes);
bool joint_abort(void);
int joint_record(OscPrefixRecord *record);
bool joint_progress(const OscBridgeCursor *cursor,OscBridgeReport *report);
bool joint_allow_reconcile(void);
bool joint_finish(void);

void *fixture_wrap(const OscProjectPrefix *);
bool fixture_copy(void *);
void fixture_free(void *);
uint64_t joint_device_peak(void);
#ifdef __cplusplus
}
#endif
