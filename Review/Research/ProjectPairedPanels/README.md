# Two query panels per SIMD group

This synthetic M5 Pro screen asks whether loading each complete K/V fragment once for two independent sets of queries buys enough time to justify testing a reader. It uses the original `m5attnl` converter and resident control. There is no model call, cache update or change to installed routing.

## What changes

Keep each 64-query block, head, 32-key slab and mask boundary. Two SIMD groups now own rows 0–31 and 32–63, respectively. In each group, the first 16-row Q panel stays resident. Each K16 update loads the second panel’s corresponding BF16 fragment from the original Q view. Two original NAX calls consume the very same immutable right-hand fragment. The two FP32 scores, maxima, sums and output tiles remain independent. Each panel sees the original ordering of K16 updates, online softmax and PV contributions.

The change covers the fully visible loop only. Mixed live/history slabs read the same dense data as before. The existing converter expands group-64 affine4 history and uses the original BF16 current rows. Each SIMD group finishes the two masked suffixes in sequence, fetching the second complete Q panel once for its suffix. All groups reach the same barriers. An invalid row may suppress a store but cannot exit early. All registered panels have 11–16 valid rows. There is no shared slab, lookahead to another key block or change to the dense layout.

For the 585 long calls on layers 0–38, the source references change as follows. These decimal byte counts exclude the unchanged converter and output stores.

| Operand | Resident TB | Paired TB |
| --- | ---: | ---: |
| Expanded K and V | 26.718 | 13.430 |
| Q including second panel reads | 0.012 | 3.320 |
| Combined | 26.730 | 16.750 |

The integer proof counts 405,500,160 fully visible and 2,193,360 masked slab visits. It charges the extra queries and the two separate drains. Group barrier visits rise from 408,442,320 to 411,384,480. The logical operand reduction is **37.335%**. With other costs fixed, at least 26.78% of combined elapsed time must scale linearly with these references for a 10% saving. Actual cache hits, compiler load hoisting, bandwidth and issue stalls are unknown.

**Spill risk is substantial.** Counting live Q, RHS, scores, outputs and row state in 32-bit equivalents gives 124 words per control lane and 212 per candidate lane, assuming two BF16 values per word. Keeping both Q panels resident would raise this estimate to 240. At a fixed register budget, a pure per-lane register limit would allow roughly 58.5% as many concurrent lanes with the candidate. The smaller group instead brings estimated state per group from 15,872 to 13,568 words. These counts omit indexing, temporaries, extra copies inside the cooperative tensor helper, allocation rounding and scheduling. They cannot predict occupancy or bound spills. MLX memory counters do not observe compiler scratch or register usage.

The [prior profile](../ProjectAttentionBudget/README.md) scales to about 15.95 s of exclusive conversion and attention in a 45.09 s request. A proportional 10% saving there would give 43.50 s. The original 30% and 60% targets require 44.59% and 146.65% of that stage respectively. Matching earlier hot helper throughput was only a modeled 2.54–2.89 s opportunity. No timing gain or hardware ceiling follows from this calculation.

## Offline use

Run from the review root with Python 3.10 or newer. The [source journal](journal.json) pins the harness dependencies under `Research/ProjectAdjacent`, the three `scripts/first_read` inputs, the private parent pair and the build outputs. The only added measurement input is `Research/ProjectAttentionBudget/report.json`. The optional parent checks regenerate the six private files in memory. Only the two original Swift inputs are read from pbench for those checks.

~~~sh
D="$PWD/Research/ProjectPairedPanels"
python3 -I -B -S "$D/mapping.py"
python3 -I -B -S "$D/test_panels.py"
# Optional source-only checks
python3 -I -B -S "$D/test_panels.py" --parent "$PBENCH/sourcem5attnl"
python3 -I -B -S "$D/panels.py" dry "$PBENCH"
~~~

## One isolated trial

For the queue owner only. Use the original pbench, matching toolchain, modules, headers, 22 linked objects and sibling qwen Release bundles. Use an M5 Pro with 48 GiB on AC. Hold the normal exclusive queue lock throughout. Both queue flags are required. Choose a fresh absolute OUT and an absent `pairedpanelsprobe` folder. Keep all generated Swift files, resources and executables private.

~~~sh
set -euo pipefail
cd "$PBENCH"
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1
DRIVER=5e94eb62d056830a0c18a0472ea4e26f62dd9a5ff8e92b3cede3dd54833deeb2
STAGE=6c6aa8b2de993555b5ded8064a92743dbdbc0c072792c22283880d6a6ea0e11e
test "$(shasum -a 256 "$D/panels.py" | cut -d ' ' -f 1)" = "$DRIVER"
test "$(python3 -I -B -S "$D/panels.py" stage .)" = "$STAGE"
bash pairedpanelsprobe/build.sh
PIN=$(python3 -I -B -S "$D/panels.py" register . "$OUT")
echo "$PIN"
python3 -I -B -S "$D/panels.py" run . "$OUT" --pin "$PIN"
~~~

Keep the external PIN and printed evidence_sha256. The CPU-only API is `replay(out,pin,evidence=None)`. Replay expects exactly the three raw files under `OUT/records`.

~~~sh
python3 -I -B -S "$D/panels.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

## Predeclared decision

* A is resident, B paired. Use AB BA BA AB BA AB AB BA on each shape. Synchronized host intervals include conversion, attention and completion. Preparation, warmup, guard checks and output validation stay outside each interval.
* Three short raw shapes exercise the kernel. The selector must decline all three, with an independent exact MLX fallback. Only the 15 long shapes count toward speed. Evaluate all 18 invalid-input checks per shape. Verify every one of 602,869,760 converter words and the 188,426,240 finite BF16 attention words per pass against MLX in warmup and every timed arm.
* Stop on compilation failure, missing rows, invalid source or clocks, any numerical mismatch, any swap-out increase, loss of AC, MLX observed peak active allocation of at least 12 GiB or a 360-second run timeout. The wall and monotonic clocks must agree within 500 ms. Keep partial evidence. Never reuse a registration after the samples file opens.
* Require at least 10% lower sum of all 15 long shape medians, and a strictly lower sum of medians in **each** pair order. Integer comparisons use twice the medians. A valid negative result can exit zero. Only `advance_to_first_reads` can justify a separate request comparison.
* A pass grants no deployment or performance credit. A later matched trial must compare original and installed controls with both seen documents in reversed orders, require at least 3% lower latency on each, identical 64 IDs and active state, all original quality and fallback checks, and the full process memory and no-swap gates.
