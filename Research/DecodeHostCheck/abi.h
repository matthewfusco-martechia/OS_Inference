#pragma once
#include <stddef.h>
#include "OscillaEngine.h"
#include "WarmRing.h"
#ifdef __cplusplus
#define CHECK static_assert
#define ALIGN alignof
extern "C" {
#else
#define CHECK _Static_assert
#define ALIGN _Alignof
#endif
#define OFF(T,F,N) CHECK(offsetof(T,F)==(N), #T "." #F)
#define STRUCT(T,S,A) CHECK(sizeof(T)==(S) && ALIGN(T)==(A), #T)
STRUCT(OscBuffer,16,8);
OFF(OscBuffer,data,0); OFF(OscBuffer,bytes,8);
STRUCT(OscProjectView,16,8);
OFF(OscProjectView,data,0); OFF(OscProjectView,bytes,8);
STRUCT(OscWarmSegment,12,4);
OFF(OscWarmSegment,submitted,0); OFF(OscWarmSegment,waited,4);
OFF(OscWarmSegment,max_inflight,8);
STRUCT(OscYieldBlock,24,8);
OFF(OscYieldBlock,ready_ns,0); OFF(OscYieldBlock,commit_ns,8); OFF(OscYieldBlock,completed_ns,16);
STRUCT(OscVetoStep,152,8);
#define STEP(F,N) OFF(OscVetoStep,F,N)
STEP(trace,0); STEP(blocks,72); STEP(saved_layers,76); STEP(restored_layers,80);
STEP(saved_bytes,84); STEP(checked_bytes,88); STEP(private_entry,92); STEP(carry_ns,96);
STEP(attempted_ns,104); STEP(encoded_ns,112); STEP(resolved_ns,120); STEP(ordinal,128);
STEP(step,132); STEP(resumed,136); STEP(rechecked,140); STEP(discarded,144);
STRUCT(OscDynamicContext,88,8);
#define FIELD(F,N) OFF(OscDynamicContext,F,N)
FIELD(receiver,0); FIELD(depth,8); FIELD(initial,12); FIELD(resumed,24); FIELD(uptime_ns,40);
FIELD(attempts,48); FIELD(retain_cut,56); FIELD(split,60); FIELD(capacity,64);
FIELD(recheck,68); FIELD(attempted,72); FIELD(discarded,76); FIELD(committed,80);

void init_trace(OscDynamicContext *, OscVetoStep *, void *, unsigned);
int check_trace(const OscDynamicContext *, unsigned, unsigned);
#ifdef __cplusplus
}
#endif
#undef CHECK
#undef ALIGN
#undef OFF
#undef STRUCT
#undef STEP
#undef FIELD
