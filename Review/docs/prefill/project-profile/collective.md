# Four SIMD groups sharing matrix operands

**Static decision.** The local macOS 27.2 SDK exposes the four-group
operation with ordinary tensor inputs in threadgroup memory and a
cooperative FP32 destination. It rejects the register input interface of
the installed one-group helper at this scope. The public interface lets
the caller issue K steps of 16 in ascending order. It gives no proof
that the inner 16 terms round identically or that the compiler emits a
faster hardware instruction. Only an isolated comparison is justified.

## Local source evidence

The [stager](../../../scripts/first_read/project_collective_stage.py) pins
the four reviewed headers by SHA-256. It checks the selected local files
at staging, registration and execution. It does not copy SDK headers.

* `MPPTensorOpsMatMul2d.h` lines 35 and 39 list the BF16 × BF16 and
  FP32 × BF16 combinations with FP32 results. Lines 182–211 describe
  explicit K16 steps and four SIMD groups. Lines 250–317 use a
  cooperative destination with ordinary inputs. Lines 322–343 require
  uniform entry at the configured scope and exactly four SIMD groups.
* `__impl/MPPTensorOpsMatMul2dImpl.h` lines 5264, 5363 and 6322 require
  one group for either cooperative **input**. Lines 6361–6396 allow the
  proposed ordinary input extents. Lines 8888 and 8936 select the
  threadgroup-input, FP32 cooperative-output calls for these two type
  combinations. Lines 14070 and 14118 cover the earlier deployment branch.
* Metal toolchain 32023 provides the ordinary `tensor_inline` view
  constructors in `metal_tensor` lines 5430–5477. These take strides in
  elements with the first axis contiguous. The implementation in
  `metal_cooperative_tensor` lines 419–520 exposes
  `is_valid_element`, capacity and storage to an inline view. No
  destination lane map is inferred from the old helper.

## Synthetic comparison

The control retains the [verified single-group helper](hot-tensor.md)
extracted from the installed packed projection and resident attention
sources. Each threadgroup now gets one 64-row left matrix and a single
right matrix. The four control groups process different 16-row slices
of those same inputs. This fixture change is necessary for one common
right operand. Compare paired measurements within this study.

The candidate loads both 16-term panels into threadgroup storage once.
All 128 threads participate in each native collective. Projections
produce 64 × 64, QK produces 64 × 32, and PV produces four 64 × 32
panels with the mixed FP32/BF16 contract. Operand preparation, barrier,
matrix operations and destination stores are inside the Metal clock.
As before, the multiply-accumulate descriptor uses the installed
relaxed-precision setting and a float accumulator. The FP32 comparison
is mandatory even when both descriptors match.

The standalone host keeps the pinned helper as the reference. A missing
capability, compilation failure or disagreement aborts the candidate.
There is no silent substitution of the helper into candidate timings.
The installed engine remains the fallback and is never edited or run.

Use a fresh private `TEST` directory. The first command runs offline.
From pbench, stage an isolated host using the existing `sourcem5attnl`.
Build and measure under the serial queue, on AC with both queue guards.

```sh
python3 -I -B -S "$SRC/project_collective_test.py"
python3 -I -B -S "$SRC/project_collective_stage.py" "$TEST"
bash "$TEST/build.sh"
PIN=$(python3 -I -B -S "$SRC/project_collective_run.py" "$TEST" --init)
python3 -I -B -S "$SRC/project_collective_run.py" "$TEST" --pin "$PIN" --run
python3 -I -B -S "$SRC/project_collective_run.py" "$TEST" --pin "$PIN" --evidence "$HASH"
```

The stage receipt is
`997dec8cc6018a751da4d288feda1331305cde0cdea9f97abfcd10a3453e8d51`.
The generated Metal digest is
`a4e8e39e79e97a83278117a24aac4a7d5098d12aad02243756430d0d29c5aaa8`.
The host compiles Metal during execution before timing. Record the
registration hash before running. For the final CPU-only command use
the report's `evidence_sha256` as `HASH`. Keep a failed attempt intact.

Eight common RHS fixtures per shape exercise distinct left rows.
Dyadic inputs admit a CPU oracle. Mixed exponents use the pinned helper
as the bitwise reference. Every dispatch overwrites a poisoned buffer
and checks every FP32 word. All six shapes must pass, covering
796,917,760 words in 24 validation and 96 timed commands. Replay checks
the CPU digests and timing records. It cannot independently derive the
mixed-precision GPU results.

Apply the [architecture decision](backend-decision.md) to each length.
Require at least six wins in eight reversed pairs on each of the two
projection shapes and the two long attention proxies. The weighted
aggregate must reach 40.897 useful TOP/s at 8K or 39.822 at 32K. A
failure retires this path at that length. Passing would justify a real
operator test. The proxy omits unpacking, causal masking, softmax,
activation and request overhead.
