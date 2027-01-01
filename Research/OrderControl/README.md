# Signed reduction order on the M5 Pro

**Pass for the isolated control.** The same macOS 26.2 Metal library that passed the [exact-grid test](../OperandTarget/README.md) also followed both registered intermediate results for one cancellation-sensitive input. The first FP32 plane matched all 512 saved words. The second plane matched its original SHA-256. Only the first plane had a raw reference. The final 512 FP32 values matched the second plane bit for bit. All 512 BF16 casts matched an independent nearest-even calculation.

## Why the order matters

The first output begins with 2²⁶, 1, −2²⁶ and 1. Rounding once gives 2. Left-to-right FP32 addition gives 1. The pinned Metal control gives positive zero. The first two approaches disagree with the original first plane on 448 and 320 of 512 words respectively. Both also miss the second hash. This makes the fixture sensitive to changes that the earlier exact-grid input could miss.

## What ran

The experiment reused the [reference shader](../ReferenceControl/README.md), compiled with Metal 4.0, fast math off and a minimum deployment target of macOS 26.2. A separate fixed observer passes the two original K16 panels to one 32-thread group. It checks both input layouts, guard regions and live buffers around the dispatch. The output contains two FP32 prefix planes, the final FP32 plane and the BF16 plane. One independent receipt checker and a second arithmetic checker agreed on the 7,168-byte stream. See the [aggregate record](observed.json).

A build admission and a later locked verification each saw four system-wide swap-ins before launch. In between, an older recipe required the previous branch tip. Verification then checked the archived recipe against the original commit and the new tip separately. All three stops remain unscored. A fresh registration passed the AC, idle, memory and unchanged swap checks. The two process estimates were 1,917,336 and 66,749,016 bytes. These samples describe this small fixture only.

## Reproduce the offline checks

Run `python3 -I -B -S Research/OrderControl/test_compare.py -v` from the checkout. The tests regenerate the registered operands and observer source, check both scalar orders and inject corruptions into a synthetic stream. To check a retained private stream use `compare_record(report, raw)` with the parsed aggregate and unmodified output bytes. That function checks inputs and arithmetic. The private supervisor records are required to authenticate launch, custody and observed exits.

## Decision

Proceed only to an independently registered [seven-projection comparison](../RelayRoles/README.md) against the retargeted control. Keep the [prior rejection](../RelayOutcome/README.md) and original service hold. This result gives no timing, attention, model-quality or whole-request credit. The standard reader and MLX fallback stay unchanged.
