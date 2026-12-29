#pragma once
#include "abi.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct SwiftCPU SwiftCPU;
SwiftCPU *make_cpu(void);
void drop_cpu(SwiftCPU *);
bool drive_cpu(SwiftCPU *, const uint32_t *, size_t, uint32_t, uint32_t,
               OscDynamicContext *, OscEmit, bool (*)(void *, uint32_t),
               bool (*)(void *, uint32_t, uint32_t, bool));
bool child_cpu(SwiftCPU *, const uint32_t *, size_t, bool, OscEmit, void *);
bool verify_cpu(SwiftCPU *, const uint32_t *, size_t, bool);

#ifdef __cplusplus
}
#endif
