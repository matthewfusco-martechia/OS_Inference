#pragma once
#include "OscillaEngine.h"
#include "PrefixDrain.h"

#ifdef __cplusplus
extern "C" {
#endif

// The fixture has model metadata, no weights and no decoding implementation.
OscProjectPrefix *fixture_create(OscPrefixWatch *, OscPrefixKey);
void *fixture_wrap(const OscProjectPrefix *);
bool fixture_copy(void *);
void fixture_free(void *);

#ifdef __cplusplus
}
#endif
