# Staggering softmax across four SIMD groups

**Stop after this [operator trial](../../docs/prefill/project-cycle2/evidence/stag-01/verified.json).** On the 15 long G64 shapes, the sums of medians with conversion were 404.017 ms for the resident schedule and 404.029 ms for staggering. The latter was 0.29% faster when it ran first and 0.17% slower when it ran second. Both orders missed the 10% requirement. All sampled comparisons matched and no shape needed more observed memory. No whole-request trial or change to the default follows from this result.

This is one isolated, synthetic M5 Pro test for the original **32K G64 resident path**. It changes no installed source. The [prior barrier test](../../docs/prefill/metal-next/barriernext/full.json) removed a midpoint rendezvous, increasing the 18-shape total from 430.31 to 433.86 ms. Here each fully visible slab retains **one unconditional threadgroup rendezvous**. Groups 0 and 2 scale and reduce their scores, exponentiate and rescale their accumulators before it. Groups 1 and 3 do so afterward. All groups still run the same SIMD barrier and ordered PV updates. Each owns its original 16 query rows. All read immutable K and V. The suffix, causal seams, masks, K16 order, normalization, converter and launch geometry are unchanged.

This gives the scheduler an opportunity to overlap softmax with matrix work from other groups. Source order cannot guarantee overlap. The compiler could reconverge the groups, duplicate instructions or spill registers. The timed variant adds no arrays, threadgroup storage or other explicit scratch. We also compare MLX active growth on each shape. Neither observation measures compiler scratch, actual occupancy, or full-process footprint.

## Before testing

Run from the research checkout with Python 3.10+. The optional parent check only reads the two frozen Swift files, verifies pinned hashes and regenerates in memory. No model or SDK is needed for offline replay. Keep private headers and the generated stage outside this checkout.

~~~bash
D="$PWD/Research/ProjectStaggeredAttention"
PB="$PWD/../inkling-native/.build-inkling/m5-backends-01/pbench"
DRIVER=5e79a31a2d987b27bb06a4b5ec37b5e6e0e24392b9ad8a3833da39aaaf4224f2
STAGE=7bc31e119d7250c574df456786203d27645b90dfee6604e5a3c568f0f202e4f0
test "$(shasum -a 256 "$D/stagger.py" | cut -d ' ' -f 1)" = "$DRIVER"
python3 -I -B -S "$D/test_stagger.py" -v
python3 -I -B -S "$D/test_stagger.py" --parent "$PB/sourcem5attnl" -v
test "$(python3 -I -B -S "$D/stagger.py" dry "$PB")" = "$STAGE"
~~~

[The journal](journal.json) binds both parent files, generated files and harness sources. Replay also needs ProjectAdjacent's adjacent.py, sources.py and journal.json, ProjectPairedPanels/sources.py, ProjectAttentionBudget/report.json and the three scripts/first_read files listed in the journal. The build requires the original pbench modules, headers, 22 Release objects and sibling qwen bundles.

## One private launch

Queue owner only. Hold the normal exclusive device lock for the entire block on an idle 48 GiB Apple M5 Pro on AC. The flags alone do not acquire the lock. Use a new absolute OUT and an absent staggerqprobe directory. Preserve the printed registration and evidence digests independently.

~~~bash
set -euo pipefail
umask 077
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
cd "$PB"
test "$(python3 -I -B -S "$D/stagger.py" stage .)" = "$STAGE"
bash staggerqprobe/build.sh
PIN=$(python3 -I -B -S "$D/stagger.py" register . "$OUT")
echo "$PIN"
python3 -I -B -S "$D/stagger.py" run . "$OUT" --pin "$PIN"
~~~

With SHA equal to the reported evidence_sha256, check the result anywhere under the same relative research layout.

~~~bash
python3 -I -B -S "$D/stagger.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

After a stopped, timed-out or interrupted run preserve all records, including any partial line. If needed obtain the diagnostic digest with `stagger.py seal "$OUT" --pin "$PIN"`. Append --partial to the replay above. The offline API is replay(out, pin, evidence=None, partial=False). The checker validates the ordered event prefix, reports completed work and the failure point and withholds timing comparisons for incomplete trials. A launch consumes its registration when samples.jsonl opens. A build error or a failure before that point has no timed evidence. Do not silently retry. Loss of AC, swap-outs, source drift, a nonzero child exit, 360 s timeout or clock disagreement ≥500 ms blocks advancement.

## Accuracy and timing gates

* Three short and fifteen long synthetic shapes use the existing full physical pitch, affine4 G64 history, live BF16 rows, seeds and MLX causal oracle. Exercise 18 unsupported inputs per shape. The selector must decline all three short requests and the independent MLX fallback must match. Their raw kernel observations earn no speed credit.
* Before timing, check 602,869,760 converter words across the panel. Separately compile the two instrumented headers in the same binary with the same MLX kernel API. Check block 31 for one head per shape, cycling head index by seven per chunk. This covers all four groups, 59–64 valid queries, every key slab and the final partial mask for that block. Only the output store pitch is rebased to 128 for the compact witness. Check both BF16 outputs against the corresponding MLX slice.
* [Trace.swift.in](Trace.swift.in) checks 424,364,544 FP32 words. Per lane/slab capture 128 QK carries, 16 scaled scores, two maxima, 16 exponentials, two factors, four sum words, 64 rescaled outputs and 128 PV carries. Check 66 normalization words per lane and 1,178,368 lane/slab tags. Compare bits including signed zero and reject nonfinites. The candidate writes inverted bits to expose missing pairs of zero writes. The two untimed trace buffers each occupy at most 188,932,096 bytes. Only aggregate counts leave the process. This samples one of 1,280 threadgroups per shape. Trace code can change compiler behavior. Both **uninstrumented** methods must separately match the full 188,426,240 finite BF16 output words at warmup and each pass.
* Time AB BA BA AB BA AB AB BA for each shape with A resident, B staggered. Synchronize before each interval and charge the same affine converter, kernel dispatch, work and drain. A separate single converter validation clock can include initial compilation and never gets subtracted. Stop on numerical or guard failure or observed MLX peak ≥12 GiB. Block advancement for any shape with greater maximum timed MLX growth on B.
* Require ≥10% lower sum of the 15 long medians and strictly lower sums in **both** order strata. Integer comparisons use twice the medians. Useful rates count two operations per valid multiply-add for QK and PV, charging conversion and softmax time. No padding credit.

The [prior profile](../ProjectAttentionBudget/report.json) priced 425.45 trillion useful operations across 39 layers. Reducing 15.981 s resident plus 0.272 s converter by 10% with conversion held fixed implies about 29.64 useful TOP/s including softmax. Transferring exclusive and inclusive command shares to a different AC mean would suggest roughly 1.59–1.63 s saved. This is a sensitivity estimate. The screen never authorizes promotion. Only advance_to_first_reads can justify a separate whole-request trial. Require ≥3% against installed controls for each previously seen document with both orders, unchanged original scores including failures, 64 exact IDs, all active prompt and final KV bytes, fresh zero reuse, full setup and drain, no swap-outs and sampled process peak below 12 GiB. Retain the original route on any unsupported input.
