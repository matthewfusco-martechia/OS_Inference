# Can a lossless change of matrix operands move the first-read target?

This is a **single model-free falsification test** of the M5 tensor instructions. No reader, checkpoint, cache or model output changes. Reducing time to first prediction by 60% from the [AC-02 original](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) would need about 65–66 effective useful TOP/s across the major operations under the assumptions below. Earlier [hot BF16 arithmetic](../ProjectArithmeticRates/README.md) reached 31–33. The test asks if the same ordered MPP helper has a faster path for binary16 operands. The hardware can use exactly the same resources or change arithmetic. Neither equivalence nor a speedup is presumed.

## What can be proved before dispatch

For one K16 step a 32-lane SIMD group computes 16 rows of 32, 64 or 128 columns. Every normal BF16 input has seven explicit fraction bits. A scaled value with unbiased exponent in [−14,15] has an exact normal IEEE binary16 encoding, including those seven bits and three trailing zeros. Either sign of zero copies unchanged. Subnormal, infinity and NaN encodings are ineligible.

* For projections and QK, begin with integers −8 through +8. An A value with unbiased exponent e permits −14−e ≤ d ≤ 15−e. A B value permits e−15 ≤ d ≤ e+14. Intersect these constraints over **every** value in the panel and select the nearest feasible integer to zero. Encode A times 2ᵈ and B times 2⁻ᵈ. Every real product in this update is identical. The FP32 accumulator is never rescaled. A different d in the next update therefore needs no carry conversion.
* For PV, preserve every bit of the FP32 left operand. Restrict its domain conservatively to signed zeros or normal exponents in [−48,48]. Use only d = 0 for V. Tiny probabilities can therefore force more fallbacks in real attention.
* An empty intersection runs the unmodified BF16 helper for the entire step. No partial rows, products or columns are dropped. [proof.py](proof.py) checks every accepted test value by an independent binary16 rounding and inverse bit test. [panels.metal](panels.metal) applies the same interval constraints with two SIMD reductions. Its bit mapping never rounds a normal input to a different significand.

That proves only input representability and the equality of mathematical products. The MPP descriptor retains the original flag permitting reduced precision. Different types can lead to different hardware accumulation, treatment of the FP32 PV input, denormals or signed zeros. Reject even a single FP32 discrepancy hidden by BF16 output rounding. No inference permission follows from a passing fixture.

## Comparator and stop policy

The [stager](stage.py) reads the pinned public MLX Swift 7ede4fd6 generated gemm_nax.cpp and steel_attention_nax.cpp. Both must yield the exact helper hash 6da6be0c… and the complete [hot-01](../../docs/prefill/project-cycle/evidence/hot-01/records) source hash 5807db03…. Keep generated source local. The public macOS SDK MPPTensorOpsMatMul2d.h lists half × half and float × half with FP32 output. A backend can still reject the cooperative descriptor. In contrast to [mixed-01](../ProjectMixedIssue/README.md), both arms call the same MPP helper, preserving the 16 × 32 × 16 descriptor, K16 sequence, no splits and FP32 destination. The input types differ. Buffer guards, compiler settings, serialization and cast kernel are inherited from that isolated screen.

Audit six shapes, each on cancellation, dyadic, mixed, forced reciprocal shifts (normal endpoints for PV), and alternating bypass/accept panels. Capture every K16 FP32 word and corresponding device BF16 conversion for eight seed tiles. Compare both casts and the per-panel branch/shift code. Check the final dyadic and mixed FP32 words against all twelve archived SHA-256 digests. The tests also reconstruct the six dyadic results with integer dots. A complete audit compares **84,213,760** FP32 and as many BF16 words. A mismatch ends the experiment before timing.

| Input class | Columns per SIMD group | K checked | K timed | Independent tiles timed |
| --- | ---: | ---: | ---: | ---: |
| Six projections | 64 | 5,120 | 5,120 | 8,192 |
| Down | 64 | 17,408 | 17,408 | 2,048 |
| QK | 32 | 128 and 4,096 | 4,096 | 16,384 |
| PV | 128 | 32 and 4,096 | 4,096 | 4,096 |

Only after all 30 audits, run two matched comparisons per timed class. The **hot** pair holds two panels in registers, with candidate inputs preconverted outside the measured command. The **charged** pair traverses physically distinct addresses for each K16 step, populated with the same repeated values. Its candidate pays for all bounds, SIMD reductions, shift selection, conversion and branching **inside** each measured GPU command. Its control loads the same BF16 data in the same order. Every timed candidate step must actually use binary16. This is favorable coverage. A discrepancy, fallback, failed command, input mutation, out-of-bounds write detected by guards or incomplete trace invalidates the timing. Check every FP32 output against the archived mixed reference, including warmups.

For each class, warm each method once and alternate mode order while running **AB BA BA AB BA AB AB BA** within each mode. A is BF16. B is the candidate. Require a faster GPU median, at least six of eight paired wins and positive median savings in both orders for **every class in both modes**. Then require at least **40 weighted useful TOP/s** in both modes at the length under consideration. A qualifying length could justify a future real-weight test only. A failed arithmetic comparison ends this path. No release or end-to-end credit is available.

## Interpretation

Use two operations per multiply-add, m = n−1 and L = 2 × 39 × m × 5,120. Useful work is L × (2 × 5,120 + 2 × 1,024 + 2 × 17,408) for the six projections, L × 17,408 for down and L × n/2 for each attention product. Sum each work count divided by its measured median useful rate before forming the aggregate rate. The reported incremental stream penalty is (charged candidate − charged control) minus (hot candidate − hot control), priced over those work counts. It includes differences in memory behavior, overlap and code generation. It is no isolated measurement of conversion latency.

Use the [exclusive combined stage share](../ProjectAmdahl/report.json) from the earlier AC dictionary traces to keep other costs fixed at current AC-02 mean × (1 − share). Add that fixed cost to the priced useful arithmetic. This optimistic scenario gives all remaining stage time to the products. It omits real affine unpack, softmax, activation, KV operations within the selected intervals and tail waste. Repeated K=4,096 chains proxy short QK and PV updates. The shared seed set, device load pattern and absence of real operands limit transfer. The powered controls are G64. No K32 timing or coverage claim follows.

| Input | Current s | Other costs s | Goal 30% s | Required TOP/s | Goal 60% s | Required TOP/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 8.255 | 0.508 | 7.224 | 35.412 | 4.128 | 65.701 |
| 32,704 | 45.091 | 2.218 | 37.979 | 35.504 | 21.702 | 65.163 |

## Reproduction

The tests use only the standard library and previous checked studies. Without the sibling public dependency, only the shader generation test skips. Dry reads that dependency into memory without compiling anything. The stager also checks the public SDK headers.

```sh
R="$PWD/Research/ProjectHalfExact"
python3 -I -B -S "$R/test_probe.py" -v
python3 -I -B -S "$R/probe.py" dry
```

The default source is ../project-interactive-check/Apps/BaselineBench/.build/xcode/SourcePackages/checkouts/mlx-swift/Source/Cmlx/mlx-generated. An identical checked directory can be supplied via --source to dry and stage. Expected stage digest fa9a6bcdf5105815f036dce3fa57a37559c4db356930e64743c1a0328ddf85a9. Shader digest 283441694221a67a05a4d7e0efec4babbf7de5c732f423573fa723d932ddd23d.

Only the queue owner should use a new private physical slot, the existing exclusive wrapper, approved interpreter, AC, idle M5 Pro and 48 GiB RAM. Environment flags alone do not acquire the lock.

```sh
set -eu
umask 077
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
OUT="$PWD/.build/half-exact-01"
bash "$LOCK" "$PY" -I -B -S "$R/probe.py" stage "$OUT"
bash "$LOCK" /bin/bash "$OUT/build.sh"
bash "$LOCK" "$PY" -I -B -S "$R/probe.py" init "$OUT"
# Save the printed plan digest independently as PIN.
bash "$LOCK" "$PY" -I -B -S "$R/probe.py" run "$OUT" --pin "$PIN"
# Set EVIDENCE to the printed evidence_sha256.
"$PY" -I -B -S "$R/probe.py" replay "$OUT" --pin "$PIN" --evidence "$EVIDENCE"
```

The run has a 120-second child limit, host and AC boundary checks, no extra swap-out pages and an elapsed-versus-wall clock tolerance below 500 ms. A plan allows one attempt. Keep failed records. An observed mismatch is a valid adverse result. For interruption before the closing clock, replay with --partial and the plan pin to return an ineligible prefix. Preserve only records/ for offline replay. Keep the private build, shader and stderr local.
