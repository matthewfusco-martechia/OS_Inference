# Short attention prerequisite

**Decision pending. Keep the verified reader and its MLX fallback.** This is a
synthetic numerical screen for the 8,192-input branch of the
[adjacent-band schedule](../../Review/Research/ProjectRequestSchedule/README.md).
It has no loader, prompt, persistent KV, request switch, or timing arm. A pass
allows review of a future combined operator only.

## Reproduce without hardware

From the performance checkout, with Python 3.10+ and the public Review tree.
These three commands render the disposable sources in memory only.

~~~sh
D="$PWD/Research/ShortAttentionGate"
PIN=275f3d37690021a8e83a577c3863a4d99f8a1887348337f42cdae044bc3e0618
test "$(python3 -I -B -S "$D/stage.py")" = "$PIN"
python3 -I -B -S "$D/test_gate.py" -v
python3 -I -B -S "$D/check.py"
~~~

The seven CPU tests check the exact source transform, 3,840 threadgroups,
K16 lane coverage, K32 masks, local stores, schedule identity, early failures,
bad lengths or witnesses, guard status, digest mismatch and partial output.
They exercise invented event streams and integer geometry. No Metal compilation
or hardware result is included.

## Why this test

Use the original short [MLX oracle and seeds](../../Review/scripts/first_read/M5AttentionNextBench.swift)
with 9,728 physical rows. Quantize synthetic BF16 planes in affine4 groups of
64, dequantize through the end and overwrite all current rows with the original
BF16 K/V. Preserve the physically distinct unused tail. Use the full Q and dense
K/V for **one stock causal SDPA per shape**. The expected MLX output has shape
1 × 40 × m × 128 and head, row, channel strides 128, 5120, 1.

The generator uses the [registered resident kernel](../../Review/Research/RegisteredSources/M5AttentionNextSource.swift)
and the unchanged [converter](../../Review/Research/RegisteredSources/M5AttentionNext.swift).
The candidate accepts the stock dense view directly. Swap the 14 K/V pitch
expressions from token-major to head-major and verify the inverse. Keep each
original QK K16 carry, rescaling, mask, PV accumulation, normalization and store
precision. Each candidate dispatch maps 320 groups of 32 × 4 threads to the
corresponding attention jobs of the proposed mixed grid. Band zero stands
alone. Retain original tile IDs and lengths. Subtract the band origin only in
the output address. An extra output row seeded at −13 by the last tile per
head catches a skipped tail bound. This guard belongs to the diagnostic only.

Shrinking qL to 512 at the second band of chunk 1 would change the inclusive
key limit of its first row from 2,560 to 3,584. With zero Q/K and a value of
one only at key 2,561, the output changes from zero to BF16 word 0x3992.
Rounding a carry of 1 + 2⁻⁹ to BF16 before subtracting one would similarly
lose the correct 0x3b00 output. These are CPU counterexamples, independent of
any observed GPU behavior.

| Test order | Previous rows | Query rows | Active keys | First band tested |
|---|---:|---:|---:|---:|
| 1 | 6,144 | 2,047 | 8,191 | 511 rows |
| 2 | 2,048 | 2,048 | 4,096 | 512 rows |
| 3 | 4,096 | 2,048 | 6,144 | 512 rows |

Within each shape use bands 3, 0, 1, 2. Reject immediately on a pitch,
shape, converter, guard, nonfinite or bit mismatch. Test the ragged band
before the first FP32 trace. Across all shapes require exactly 37,746,688
dense K/V words, 31,452,160 BF16 outputs and 61,440 canaries. The nine
unsupported-input checks on each shape include the wrong pitch with otherwise
correct dimensions. The first chunk, layer 39 and held final token have no
proposed changes.

For each band's last Q tile, compare one additional pair of separately
instrumented kernels, heads 0, 4, 5 and 39 in band-number order. Use the
[existing witness sites](../../Review/Research/ProjectStaggeredAttention/sources.py)
without staggering. The token-major resident and head-major candidate emit
oppositely encoded FP32 payloads and explicit full/edge tags. Check 92,998,656
FP32 words including signed zeros, all tags and each instrumented tile's BF16
output against MLX. Only MLX final words are directly observable. These
synthetic checks cannot attest to the hidden MLX intermediates, another
compiler specialization, an actual model state or a future fused kernel.

## One optional physical check

Only the coordinator may perform this section under the existing exclusive
device supervisor on a 48 GiB M5 Pro on AC. The flags below do not acquire a
lock. Use the approved historical [22-object kit](../../Review/Research/ProjectAdjacent/sources.py)
with its original lib modules and headers, plus the matching three Release
bundles. A different kit requires a new review. Bind their inventory, toolchain,
the stage pin and binary digest externally before launch. The build script
verifies source and object hashes. Module, bundle and compiler authentication
remain with the coordinator.

Set KIT and RELEASE to the two approved roots, and OUT to a **new**, absolute
canonical disposable directory outside this checkout with an existing parent.
Keep generated code, logs and build products private.

~~~sh
set -eu
umask 077
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
test "$(python3 -I -B -S "$D/stage.py" --out "$OUT")" = "$PIN"
bash "$OUT/build.sh" "$KIT" "$RELEASE"
shasum -a 256 "$OUT/manifest.json" "$OUT/bench"
~~~

Use the following child command once inside the supervisor. Require continuous
AC, zero swap-outs, the existing pressure and sampled process limit below
12 GiB, a 180-second wall timeout or a stricter existing limit, clean child
exit and successful external guard. Stop on build or JIT failure or any
uncertainty. Preserve stdout verbatim, stderr separately and both statuses even
when interrupted. No automatic retry. The child checks the MLX allocator peak,
which cannot establish a whole-process bound.

~~~sh
OS_SHORT_ATTENTION_GATE=1 "$OUT/bench"
~~~

Replay using the independently retained stdout SHA-256, child status and
outer status. Missing codes, custody, guards or mismatched bytes disqualify
the result. The offline function accepts supplied statuses and cannot
authenticate a supervisor by itself.

~~~sh
python3 -I -B -S "$D/check.py" --events "$EVENTS" --stage "$PIN" \
  --sha "$SHA" --child-code "$CHILD" --outer-code "$OUTER"
~~~

Require 32 complete compact JSON lines from begin through done. A stopped,
partial or failed stream remains adverse evidence. Invalid event grammar or
source drift raises an error. The success label is `synthetic_numerical_pass`.
All verdicts retain `reader_allowed=false`.

Only later could a full-width versus serial-band versus mixed-grid comparison
charge splitting, launches, residency and completion. The earlier model
requires at least 8.65% / 5.94% paired savings at 8K / 32K to project 3%
of each first-ID wait. Require that margin after costs in both orders and
at both lengths, unchanged precision and fallback, followed by independent
whole-reader verification. The prior model cannot support a 30% or 60%
claim from this schedule alone.
