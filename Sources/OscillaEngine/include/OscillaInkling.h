#pragma once
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
// Single text request. The graph adapter owns its cache and device handles.
// submit queues one greedy prediction, using prefetched logits for step zero.
// read consumes the oldest prediction. finish drains any unused lookahead.
typedef struct {
    void *context;
    bool (*submit)(void *, uint32_t step);
    bool (*read)(void *, uint32_t *token);
    bool (*finish)(void *);
} OscInklingBackend;
typedef bool (*OscInklingEmit)(void *, uint32_t);
bool osc_inkling_generate(OscInklingBackend backend, uint32_t limit,
                          OscInklingEmit emit, void *user);
#ifdef __cplusplus
}
#endif
