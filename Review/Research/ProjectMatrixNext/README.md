# Can the system affine-int4 operation beat the packed NAX path?

**Retire this layout.** The [recorded trial](../../docs/prefill/project-cycle2/evidence/affine-01/verified.json) stopped on the first 2,048 × 5,120 × 17,408 shape during view setup, before issuing a candidate multiplication. The Metal control verified five numerical witnesses over a 35,651,584-element output. The local guard reported an alias failure. The evidence identifies the setup phase. It cannot distinguish a null view from a type or dimension mismatch, or establish which operand caused it.

Seven shapes remain untested. There is no candidate time, numerical comparison or model result. A separate experiment can test physically contiguous inputs. The result here applies to the attempted view layout only.

## Original registration

**One API, one layout, one attempt.** This is an optional,
isolated experiment for the 48 GiB M5 Pro. No measured speedup or support
for this layout is assumed. The previous MPSMatrix study
used ordinary dense arrays. Here MPSNDArrayQuantizedMatrixMultiplication
receives the original raw unsigned nibbles, scales and biases in a single
operation. An internal dequantization, transpose or scratch allocation is
possible. The API does not promise ordered K16 accumulation, BF16 operands
or even this particular mixed type combination. A hardware check can
falsify compatibility. Passing these samples would still leave the general
arithmetic and integration questions open.

## Why this API

The [pinned SDK headers](probe.py) make three different contracts visible.

* MetalPerformancePrimitives `MPPTensorOpsMatMul2d.h` lines 58–61 list
  BF16 × unsigned 4-bit to FP32. In
  `__impl/MPPTensorOpsMatMul2dImpl.h` lines 6279–6303 the optional right
  scale plane takes UE8M0 and 32-element blocks with a transposed RHS.
  Lines 6320–6325 and 6370–6405 require constant K for cooperative inputs
  and a multiple of 32 for static sub-byte SIMD products. This leaves
  no direct substitution into the installed K16 descriptor. Even if
  available, a power of two times a nibble cannot encode 1912/2048.
  There is no additive bias argument to this operation.
* The regular blockwise path of `MPSGraphQuantizationOps.h` lines
  172–204 requires a zero point with the input type. For the witness
  below, all 16 BF16 levels are distinct and nonzero. With one four-bit
  code per level, even an arbitrary permutation uses the code equal to the
  zero point. A separate bias and BF16 rounding would need extra work.
* `MPSNDArrayQuantization.h` lines 20 and 73–105 and
  `MPSNDArrayQuantizedMatrixMultiplication.h` lines 17–33 permit an
  affine descriptor with scale and minValue, zero point omitted, and
  common transpose for codes and parameters. That represents the right
  **formula**. The implementation must demonstrate the grouping, operand
  rounding, output precision and reduction empirically. Type constants
  alone establish none of them.

## Fixed comparator and protocol

Use one scale and one additive offset per group of 64 weights.
Every process uses synthetic values. The layout is
`X[m,k] BF16`, `W[n,k] UInt4` low nibble first,
`scale[n,k/64] BF16` and `minValue[n,k/64] BF16`. MPS sees two leading
unit dimensions and aliasing transpose views of the latter three arrays.
All four arrays use the same buffers as the packed control. The MPS
result must be FP32. Its separate BF16 conversion is a kernel in the
same timed command. Requiring FP32 lets us test the exact values of the
operation being timed. A BF16-only output would hide intermediate errors.

The stage reads both installed packed adapters with pinned hashes, the
MLX `utils()` preamble and the vector header, then instantiates the
same `qmm_t_nax_staged_impl<T,64,4,U,64,64,64,16>` twice. The BF16
store is timed, and the FP32 store audits every word. The dispatch
preserves the four-tile stripe, 128-thread groups, staged 64×72 banks
and clamped tail rows in the [packed comparator](../ProjectDeviceMatrix/DeviceMatrix.swift).
This is a standalone Metal invocation with safe math and the OS-specific
4.0/4.1 language setting. It omits the MLX graph, activation and multi-output
fusion. In particular, the real 32K path fuses gate/up/SwiGLU. This screen
uses one comparably sized single projection twice in the cost estimate.

Run gate/up 5120→17408 then down 17408→5120 at each of 2048, 2044,
2047 and 2043 rows, in that order. Before timing each geometry, verify
finite packed control outputs, CPU round-to-nearest-even and one column
of five independent witnesses. In order these test the following cases.

1. Scale −137/2048 and bias 1, codes 0 and 1. The rounded difference
   must be 136/2048.
2. Same metadata, codes 14 and 15. The rounded difference must be
   137/2048. Moving the affine transform after the dot would collapse
   these [two rows](../ProjectExactCodes/README.md).
3. Weight 1 at positions 0, 16 and 32, activations 4096, 1/8192 and
   −4096. In this order FP32 drops the small contribution, giving zero.
   Early cancellation gives 1/8192.
4. Position 64 starts the second group, with expected −1/2.
5. Position K−1 uses high nibble 12 with expected 5/128.

Compare **every** FP32 and BF16 word to the packed control. Preserve
the mismatched counts and witness indices. A software error, unsupported
layout or mismatched word stops the attempt immediately. Unreached
shapes stay untested. A successful alias call by itself cannot establish
backend support. Guards, source checksums, one warm pair and eight
measured pairs per shape are required. For each pair one arm runs first,
alternating the order according to the frozen array
`AB BA BA AB BA AB AB BA`. Time a single command from host creation to
completion and separately its GPU interval. Setup of reusable views and
kernels, synthetic input generation, output poisoning, verification and
hashes fall outside timing for both arms. Recheck the candidate's FP32
and BF16 words and stock BF16 words on every dispatch.

## Stop threshold

The [AC-02 arithmetic estimate](../ProjectArithmeticRates/README.md)
found 32.55 and 31.37 useful TOP/s on the best repeated-panel K5120
and K17408 helpers. Those observations do not set hardware limits.
For an intentionally generous estimate give the three products *all*
exclusive [FFN command time](../ProjectBlockBudget/report.json),
including activation. Transfer the earlier dictionary share to the
AC-02 matched current mean and charge every other stage unchanged.

| Prepared IDs | Modelled FFN seconds | Time left at 30% | Needed TOP/s | Time left at 60% | Needed TOP/s |
|---|---:|---:|---:|---:|---:|
| 8,192 | 5.525 | 4.494 | 38.0113 | 1.398 | 122.188 |
| 32,704 | 21.884 | 14.772 | 46.1740 | −1.505 | Impossible under this assumption |

Count `2 × 39 × (IDs − 1) × 5120 × 17408 × 3` useful operations.
Sum measured medians with weights 2 for the gate/up size and 1 for
down, times 39 layers. Count three full chunks and one tail at 8K,
15 full chunks and one tail at 32K. No other projections get credit.

Require all eight preflights and timed checks exact. Each length can
then qualify for **further testing only** if all four shapes win ≥6/8
GPU pairs, the median paired GPU saving is positive for both orders,
both GPU and host medians fall, and both weighted rates reach the
unrounded 30% requirement. The criterion prioritizes a different
arithmetic path and intentionally retires smaller effects. A qualifying
result still requires a separately approved real-weight block comparison
including activation, memory accounting and proof of ordered arithmetic
before considering clean first reads with exact IDs and active cache
checks, <12 GiB process footprint and zero swap-outs. No inference,
checkpoint, private prompts or release settings enter this screen.

## Reproduce from the research root

CPU only, using Python 3.11 or later. The optional source arguments verify
the SDK and privately generated control entirely in memory.

~~~sh
D="$PWD/Research/ProjectMatrixNext"
PB="$PWD/../inkling-native/.build-inkling/m5-backends-01/pbench"
MLX="$PWD/../qwen-prefill/.build/checkouts/mlx-swift"
python3 -I -B -S "$D/test_probe.py"
python3 -I -B -S "$D/test_probe.py" --pbench "$PB" --mlx "$MLX"
python3 -I -B -S "$D/probe.py" budget
~~~

Only the coordinator may build and launch in the existing AC queue. Set
OUT to a fresh private directory name and LOCK to the coordinator's
exclusive wrapper. The wrapper supplies or inherits OS_CORE_QUEUE=1 and
OS_LOCAL_M5_QUEUE=1. Expect a 150-second maximum process duration.
Generated MLX source, native artifacts and private stderr stay local.

~~~sh
set -eu
STAGE=$(python3 -I -B -S "$D/probe.py" stage "$OUT" --pbench "$PB" --mlx "$MLX")
test "$STAGE" = 81df2e30c45ffc389ed166137eb6927e7801acecafe5459fe0fd081b1295d6d4
bash "$LOCK" bash "$OUT/build.sh"
PIN=$(python3 -I -B -S "$D/probe.py" init "$OUT")
echo "$PIN"
bash "$LOCK" python3 -I -B -S "$D/probe.py" run "$OUT" --pin "$PIN"
~~~

Archive only the three files in `OUT/records` after inspection. Copy the
returned `evidence_sha256` to SHA independently. The generated comparator
hash is `414bcc2b9c914baafec89476bf8ef30876fdc9731632c0f0f0b0f37f9f13dd0e`.
No SDK or private source is required for replay.

~~~sh
python3 -I -B -S "$D/probe.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

The Python API `replay(Path(OUT),PIN,SHA)` returns the same object.
A successful replay confirms the record even when the attempt stopped.
Inspect `complete`, `failure`, each row's `status` and
`lengths[length].advance`. A tagged nonzero exit records only the last
known stage, without guessing a cause. The local `private.stderr` may
explain it. A timeout, missing device identity, changed input, AC change
or swap-out invalidates the attempt. Keep incomplete evidence and do
not rerun with relaxed checks. No alternative width or data type is
registered.
