// Private benchmark only. Swift passes the MLX GPU stream's index.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int osc_profile_configure(void);
int osc_profile_begin(int stream, int n, uint64_t origin);
int osc_profile_open(int chunk, int layer, int stage, int m, uint64_t outputs);
int osc_profile_close(void);
int osc_profile_report(uint64_t end);
#ifdef __cplusplus
}
#endif
