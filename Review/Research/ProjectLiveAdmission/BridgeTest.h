#pragma once
#include "LiveAdmission.h"
#ifdef __cplusplus
extern "C" {
#endif
OscLiveGate* osc_test_two_agents(uint64_t row, uint64_t cap, OscLiveRequest *second);
bool osc_test_finish(OscLiveGate *, unsigned expectedDebits);
void osc_test_cpp_checks(void);
#ifdef __cplusplus
}
#endif
