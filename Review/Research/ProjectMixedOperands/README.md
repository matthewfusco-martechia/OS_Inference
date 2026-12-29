# Can MPP consume the shared weight panel directly?

**Measured decision · Retire this path.** The [operator comparison](../../docs/prefill/project-cycle2/evidence/operand-01/verified.json) passed all arithmetic and layout checks. Across the seven projection roles the candidate took 0.156% longer at 8K shapes and 0.061% longer at 32K shapes, with zero of six shape wins per length. Test order reversed the sign of the apparent saving. Peak net allocation growth matched the original in both comparisons. No whole-reader trial qualifies.

This is one isolated operator test for the two frozen Apple M5 Pro first-read routes. It requires the actual 14B affine4 weights, seeded synthetic BF16 activations and zero changes to any reader. It has no deployment or timing authority.

## What changes

The control has four independent SIMD groups per 64×64 output tile. Each computes 16 rows with two successive 16×32×16 MPP calls per K16, copying both operands into cooperative tensors. [The new loop](mixed.metal) retains A in registers, views one 16×64 subsection of the current BF16 weight bank with strides 1 and 72, and submits **one** 16×64×16 MPP call. The FP32 accumulator lives through all 320 or 1,088 ascending K16 steps. Its 32 values per lane rejoin the four original output fragments before the exact original store, including BF16 gate and up rounding and the precise long-path SwiGLU.

The candidate preserves the affine4 loader, 18 KiB double buffer, barrier sequence, full activation lookahead, tail clamps, grid and original Q/O selection. No weight repack, extra pass, reordered reduction or auxiliary device tensor enters the timed calls. The [rolling probe](../ProjectPromptOverlap/README.md) changed A prefetch and lost all measured shapes. Its pinned comparator and clocks are reused here, with its kernel transform replaced. [Square](../ProjectSquare/README.md) supplied two cooperative inputs. [DeviceMatrix](../ProjectDeviceMatrix/README.md) expanded the weights to device tensors for a multi-group full-K reduction.

In the reviewed SDK, MPPTensorOpsMatMul2dImpl.h lines 6320–6400 require one SIMD group and static K with a cooperative input. The N restriction to 16 or 32 applies when **both** operands are cooperative. Lines 11118 and 11286–11291 (also 15768 and 15937–15943) dispatch cooperative BF16 × threadgroup BF16 to cooperative FP32. This establishes the source-level branch. The compiler or device can still refuse the shape, change lane ownership or lower it to multiple instructions.

## Gates

* The first device operation checks the layout before the Swift checkpoint reader opens the model. The parent separately hashes the frozen model before process start and after success. [The basis probe](witness.metal) uses four scaled identity panels in the second padded bank, poison in the first and in padding, and distinct activation values for each row and channel. One 128-thread group records 4,096 FP32 values after each of four K16 steps. [The CPU oracle](geometry.py) predicts the exact SHA-256 over all 16,384 little-endian words. The digest must equal a95851b3e58f598bf183d9734b8bbd03f45804efd89b803dd32865b6113f1f96. The four integer prefix factors are 1, 5, 17 and 49. They fit exactly. This checks placement and order but gives no proof for arbitrary FP32 sums.
* An unavailable layout, invalid capacity or custom kernel failure stops the attempt. Retain partial files and the error privately. No fallback can substitute for the candidate within this screen. All original control and fallback paths stay separate. The remaining probes compare all 84 real-weight FP32 result arrays and 1,200 BF16 warm or measured arrays against the original packed and MLX controls, including signed zeros. The affected fused product has its own pre-activation FP32 audit. Require all 12 shapes, eight negative guard fixtures each, matching historical inputs and references, idle output directories, intact build pins, AC power and zero new swap-outs.
* Time from graph creation through GPU completion. Warm one AB pair then measure AB BA BA AB. Use all seven projection roles, layers 0, 19 and 38. Sum each arm's four-observation medians weighted 3:1 for 2,048/2,047 or 15:1 for 2,044/2,043. Keep FFN-only timing descriptive. After study-wide correctness each length needs both orders faster, at least four of six shape wins including two full shapes, no higher maximum MLX incremental peak on any primary shape, no below-retained-output reading, and the registered weighted cuts below. Any failure retires that length.
* Even a pass only supports **consideration** of a separate whole-prompt comparison. Require both orders, first prediction, full IDs, exact active KV and all quality outcomes including errors, unchanged command counters and pre-mutation fallback, under 12 GiB sampled process peak and zero new swap-outs. Q, K, V and O here are individual products. The bundle does not execute attention, read a prompt, measure process memory or check a cache.

## Scale of the hypothesis

| Fresh IDs | Logical MPP calls, old → new | AC first ID | Exclusive projection proxy | Minimum weighted cut | Padded TOP/s for 3% / 30% / 60% |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 12.882 → 6.441 billion | 8.255 s | 6.675 s | 3.72% | 32.84 / 37.39 / 82.83 |
| 32,704 | 51.527 → 25.764 billion | 45.091 s | 27.112 s | 4.99% | 32.77 / 42.21 / 226.79 |

Every layer and chunk has 2,580,480 K64 blocks × 4 SIMD groups × 4 K16 updates. Each new call accounts for 2 × 16 × 64 × 16 operations. Over 39 layers with four or sixteen chunks, padded work remains 211.055 or 844.219 trillion operations. Divide this by the [transferred exclusive time](../ProjectFreshArchitecture/README.md) minus the desired saving for the required rate. The 3% gate uses current TTFT, while the 30% and 60% targets use the original AC-02 means. At [prior hot helper rates](../ProjectArithmeticRates/README.md) even free packing and hidden overhead suggest only 1.51–2.67% and 2.02–3.31% whole-wait reductions depending on overlap. The critical question is whether the alternate lowering can improve the measured arithmetic rates. Source calls establish no instruction count, memory bandwidth or speed gain.

## CPU checks and private run

From the research root the default tests need Python 3 and the standard library. The last command additionally reads only the frozen Swift inputs from the absolute pbench path and regenerates the sources in memory. Replay uses the [prior comparator and dependencies](../ProjectPromptOverlap/README.md), without model, SDK or private build files.

~~~sh
D="$PWD/Research/ProjectMixedOperands"
python3 -I -B -S "$D/geometry.py"
python3 -I -B -S "$D/test_probe.py" -v
python3 -I -B -S "$D/test_probe.py" --parent "$PB" -v
~~~

Only the exclusive queue owner runs the remaining private steps, using the same M5 Pro, checked SDK, checkpoint, release libraries and working directory as rolling-01. Hold the existing lock. Set both OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE to 1. Supply an absent absolute OUT with an existing parent. Keep generated sources and logs private. No previous staging subdirectory is used. The native timeout is 360 seconds.

~~~sh
set -eu
cd "$PB"
test "$(python3 -I -B -S "$D/probe.py" stage .)" = 81b9d35ca66d1b2f2ca9221006e980009e28d7d2c9504b25d6abe882ba8dcba7
bash mixedoperands/build.sh
PIN=$(python3 -I -B -S "$D/probe.py" register . "$OUT")
echo "$PIN"
OSCILLA_MODEL_DIR=../qwen/profile python3 -I -B -S "$D/probe.py" run . "$OUT" --pin "$PIN"
~~~

Keep PIN and the reported evidence_sha256 independently as SHA. Only complete records/plan.json, samples.jsonl and clock.json can be replayed. An interrupted or rejected launch must never be retried in its output slot.

~~~sh
python3 -I -B -S "$D/probe.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

Python API is replay(out,pin,evidence=None). Driver SHA-256 is f03918fc7e09aedf1efb4e81cf9afa7dc6dda5d907241f9e05c4dd9d832fe55d. Generated MixedSource.swift SHA-256 is 470ce7bb6192856aef6bd8ed6e8a960e0474a5087e91881977e9b25433ce8533.
