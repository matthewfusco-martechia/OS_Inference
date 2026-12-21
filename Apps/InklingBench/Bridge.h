#pragma once
#include "OscillaInkling.h"
#include "mlx/c/array.h"
#include "mlx/c/stream.h"
#ifdef __cplusplus
extern "C" {
#endif
bool osc_inkling_experts(mlx_array*, mlx_array x, mlx_array ids, mlx_array caps,
    mlx_array gate, mlx_array gs, mlx_array gb, mlx_array down, mlx_array ds,
    mlx_array db, mlx_stream);
uint64_t osc_inkling_calls(void);
typedef bool (*OscForward)(void*, mlx_array, mlx_array*);
bool osc_inkling_run(mlx_array logits, uint32_t limit, OscForward, OscInklingEmit, void*, mlx_stream);
#ifdef __cplusplus
}
#endif
