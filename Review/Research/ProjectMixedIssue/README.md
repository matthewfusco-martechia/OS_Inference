# Can two Metal matrix APIs contribute throughput together?

**Single-use falsification only. All promotions disabled.** The existing
[hot-panel study](../../docs/prefill/project-profile/hot-tensor.md)
reached about 33 useful TOP/s on the M5 Pro. The earlier
[two-stream study](../ProjectDualStream/README.md) scheduled independent
pieces that used the same NAX matrix path. Here the second piece uses
`simdgroup_multiply_accumulate` with BF16 inputs and FP32 destinations.
The system could lower both APIs to the same execution resources.
A concurrent encoder allows overlap without proving independent issue.

## Stop on the first arithmetic difference

The [stager](stage.py) verifies the installed M5 projection and attention
headers, requires their K16 helper to be identical, then reproduces the
[hot-01 shader](../../docs/prefill/project-cycle/evidence/hot-01/records/plan.json)
hash before extracting its projection control. Both APIs receive the
same BF16 words. The original helper performs two 16×32×16 products for
a 16×64 output in each K step. The [second operation](classic.metal)
uses two successive K8 calls in ascending order for each 8×8 submatrix.
Each output has one owner across the entire inner dimension. These API
calls could round differently even with the same data and K order.

Test K=5120 then K=17408. At each K, test seven cancellation patterns
around K8 and K16 boundaries with one mixed seed, then the original
dyadic and mixed exponent panels. The recurring inputs contain two
distinct K16 steps. The adversarial input combines ±4096 and small
multiples of 1/8192. In FP32, first combining a small value and 4096
can lose the small term before cancellation.

At every K16 boundary capture **all** eight 16×64 accumulators. The
same GPU BF16 conversion processes both traces after capture. Compare
each FP32 and BF16 word, including signed zeros, and report paired
SHA-256 digests over the full traces. Recheck control BF16 conversion
by CPU round-to-nearest-even. Reproduce the [archived FP32 tail hashes](../../docs/prefill/project-cycle/evidence/hot-01/records/trials.jsonl)
for both historical inputs. The replay regenerates all input hashes.
Each K5120 check compares 2,621,440 positions per dtype and each K17408
check compares 8,912,896. The first differing K16 endpoint is reported
as `first_bad_k`, with zero for an exact match.

Any difference ends the process before timing. A pipeline refusal or
interruption leaves an incomplete result. Passing these inputs cannot
establish equivalent rounding for every possible operand or checkpoint.

## Conditional hot-panel comparison

Only after six exact comparisons can the host create the timed
pipelines. The two matrices are 2048×5120 by 5120×17408 and
2048×17408 by 17408×5120. These are the physical FFN product sizes
with the short final rows included as padding. They repeat eight
small panels, omitting affine decoding, activation, memory traffic of a
full matrix and tail masking. This isolates arithmetic opportunity.
Each of the two disjoint dispatches has its own output buffer. The
encoder must report concurrent mode. Both dispatches read the same
immutable inputs and use four SIMD groups per threadgroup.

| Arm | First 11/16 of 64-column stripes | Remaining 5/16 |
|---|---|---|
| A | NAX | NAX |
| B | NAX | SIMD-group matrix |
| C | SIMD-group matrix | SIMD-group matrix |

For each shape, warm each arm once. Then run all six orders
`ABC CBA BCA ACB CAB BAC`. Each arm occurs twice in each position
and three times before each other arm. Time the entire completed
command and report host duration separately. Poison and check every
output word against the previous mixed FP32 reference, with 256-byte
guards around every buffer. Hash inputs before and after use. All checks
and initialization are outside the recorded timing intervals.

A descriptive signal requires both shape medians faster than both
homogeneous arms, five of six GPU wins per comparison and positive
median savings in each order. Also require the mixed weighted rate
to reach 37.39 useful TOP/s at 8K or 42.13 at 32K, rounded upward
from the [AC-02 projection-only estimates](../../docs/prefill/project-cycle2/evidence/ac-02/summary.json).
Price all K5120 work at the wide gate rate and K17408 work at the down
rate. Charge 2048 physical rows per chunk but count only `IDs − 1`
useful rows across 39 layers. This extrapolates to narrower Q/K/V/O
products, and omits practical integration and fused epilogue costs.

The split gives an ideal 16/11 speedup over homogeneous NAX **if**
running the first part takes exactly 11/16 as long and the other
dispatch fits wholly inside it. The APIs may share resources, spill
or serialize. This test cannot identify a silicon limit, qualify
predictions or active cache bytes, or allocate request-level savings.

## Commands

From the research root, Python 3.11+ with only the standard library:

~~~sh
D="$PWD/Research/ProjectMixedIssue"
SRC="$PWD/../inkling-native/.build-inkling/m5-backends-01/pbench/sourcem5attnl"
python3 -I -B -S "$D/test_probe.py"
python3 -I -B -S "$D/test_probe.py" --source "$SRC"
~~~

The optional source test verifies local SDK headers and assembles the
private shader in memory without compiling. The coordinator alone builds
and launches. Set OUT to a new absolute private directory and LOCK to
the existing serial M5 wrapper with OS_CORE_QUEUE=1 and
OS_LOCAL_M5_QUEUE=1. Require AC power and zero swap-outs.

~~~sh
set -eu
STAGE=$(python3 -I -B -S "$D/probe.py" stage "$OUT" --source "$SRC")
test "$STAGE" = d15e2e1689695d6fda198f74fd373c6645813b0c2e9fb190ae2f0d952e6d017f
bash "$LOCK" bash "$OUT/build.sh"
PIN=$(python3 -I -B -S "$D/probe.py" init "$OUT")
echo "$PIN"
bash "$LOCK" python3 -I -B -S "$D/probe.py" run "$OUT" --pin "$PIN"
~~~

Keep the registration pin and returned `evidence_sha256` separately.
Preserve only `records/{plan.json,events.jsonl,clock.json}` after
inspection. The SDK-derived shader, binary and `private.stderr` stay
local. The registered shader digest is
`586e77089582632c6c1e3419cdd077c936b15aefb1aa468c0780c231eff39d7b`.

~~~sh
python3 -I -B -S "$D/probe.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

Replay needs this directory alone and no SDK. The Python API is
`replay(Path(OUT), PIN, SHA)`. A valid negative replay may exit 0.
Inspect `failure`, `checks`, `arithmetic_exact` and `complete`.
If a hard interruption leaves a stopped attempt without a clock,
use `replay "$OUT" --pin "$PIN" --partial` to seal the available
prefix, then repeat with its evidence digest. Any unfinished last
line contributes to that digest and its byte count is shown. Missing
clock, interruption, bad power or a failed numerical guard prevents
any timing conclusion. Never resume a spent registration.

## Measured decision

**Retire the mixed path.** The [M5 execution](../../docs/prefill/project-cycle2/evidence/mixed-01/verified.json) stopped on the first adversarial K=5120 fixture. The first mismatched endpoint occurred at K=16. Of 2,621,440 intermediate positions, 976,381 diverged in FP32 and 658,038 in BF16. All values were finite. No timing commands ran, including warm-ups. The comparison establishes a numerical difference on this fixture. It cannot establish concurrency, task quality or a first-token gain.
