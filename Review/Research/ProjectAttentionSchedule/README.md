# Direct K and V for complete 32K attention slabs

A single synthetic test of the installed M5 Pro G64 reader. It asks if a larger native matrix operation can keep more of the full visibility loop busy. It cannot enable a model route.

The [profile](../ProjectAttentionBudget/README.md) attributes 15.981 seconds of a 44.965-second profiled prompt to resident attention with softmax and 0.272 seconds to expansion. Each dense K/V row is already converted once per call for all five query heads. There is no fivefold conversion saving. [Grouped unpack](../../docs/prefill/m5-attention/README.md), [paired queries](../ProjectPairedPanels/README.md), [adjacent history](../ProjectAdjacent/README.md) and [staggering](../ProjectStaggeredAttention/README.md) targeted different sharing and overlap mechanisms.

## What changes

The [generator](sources.py) checks both original Swift files and the earlier proof harness. It specializes only full visible slabs of the frozen m5attnl loop. One SIMD group still owns 16 queries. The historical affine4 converter, current BF16 rows, K/V pitch of 1,024 words, query panel, group-of-five head indexing, scale, online softmax, output rescaling, barrier position, causal edges and output normalization remain in place.

* The [candidate](slab.metal) issues one 16×32×128 score product with cooperative BF16 Q and ordinary transposed device K. Two 16×64×32 updates use cooperative FP32 probabilities and device BF16 V. The original midpoint barrier precedes the second half. All four groups reach this barrier even on a bad layout.
* The control issues eight K16 score updates and eight K16 value updates per SIMD group on these slabs. In the 15 long cases, 259,936 of 261,342 slab visits per query head take the complete path. Issuing three source calls instead of sixteen changes neither logical FLOPs nor required K/V values. Hardware traffic, registers, overlap and instruction count remain unknown. The explicit operands can increase pressure by keeping both Q views or an extra 32-word output destination live. No additional device tensor or threadgroup array is requested by the timed kernel.
* The pinned MPP implementation header accepts the mixed address spaces at lines 6320–6396, 11288/11320 and 15938/15970. The both-cooperative-input K restriction does not apply. Capacity and lane validity are checked. An unsupported layout poisons the output. Compiler support, fragment ownership and internal K reduction order remain empirical requirements.
* Three 8K cases require selector rejection, exact MLX fallback and stock-only diagnostic comparisons. Both 8K timing labels use the original resident operator. They do not estimate m5extended latency or enter the 32K statistic. An actual 8K customer request stays on the unmodified reader.

## Numerical proof and decision

The [journal](journal.json) pins all generated sources, build script, two original inputs, generator, Metal sections and prior harness. The private stage also checks 22 link objects. A diagnostic launch compares query block 31 of one rotating head per shape to the installed K16 source. Each lane writes 184 observable FP32 words per slab, plus 66 after normalization. These are raw and scaled scores, maxima, probabilities, exponential factors, scaled and updated sums, rescaled and updated output, reciprocal and normalized output. The comparison uses inverted candidate bits and branch tags. It checks 216,971,776 FP32 words and 1,178,368 tags, including short controls. The inside of a single MPP call is unobservable. Passing this finite screen would not establish general reduction equivalence.

Every dense K/V word and every warm and timed BF16 output must match the independent MLX oracle. Require all 18 cases, 324 input rejection checks, both warmups, 288 timed observations, exact branch and finite-word checks, original source identities, AC endpoints, no swap-outs, measured MLX peaks below 12 GiB and no extra maximum timed allocation growth in any shape. Peaks do not bound total process memory or compiler scratch.

Only after exactness, compare synchronized host time including conversion, graph construction, attention and completion. Never subtract the separate converter observation. For 15 long shapes require at least 10% lower sum of eight-sample medians and strictly lower sums in both ordering strata. A 10% saving transferred proportionally to the earlier exclusive/inclusive command intervals would suggest 1.59–1.63 seconds off a different 45.091-second AC mean. This leaves the original 30% and 60% targets open. No actual first token was measured by the operator.

The replay field advance_to_first_reads means eligibility for separate review only. Require at least 3% lower measured TTFT on each previously seen dictionary and logbook under reversed controls, exact all 64 IDs, all active prompt and final KV bytes, preserved scores including failures, charged setup and drain, zero reuse, no swap-outs and a sampled process peak below 12 GiB before any further decision. Keep the installed path for unsupported input. Never retry a touched request.

## Reproduction

From the research checkout, with PB pointing to the existing private pbench, the last two commands only read the pinned Swift inputs in memory. The default tests need only Python and the public study dependencies.

~~~sh
D="$PWD/Research/ProjectAttentionSchedule"
python3 -I -B -S "$D/test_schedule.py" -v
python3 -I -B -S "$D/test_schedule.py" --parent "$PB" -v
python3 -I -B -S "$D/schedule.py" dry "$PB"
~~~

Only the coordinator runs these next commands under the existing AC lock with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. Use the original M5 Pro 48 GiB and pinned MPP headers, Release libraries and bundles from the staggered operator study. Use a fresh absolute OUT and retain PIN and the printed evidence hash independently. No model or request files are used. The process timeout is 360 seconds. Generated headers and build logs stay private.

~~~sh
set -eu
test "$(python3 -I -B -S "$D/schedule.py" stage "$PB")" = e79f44003ab57d0847085d673641f2dd4e9742404f82a94f0646dbf0e1cb0e08
bash "$PB/slabschedule/build.sh"
PIN=$(python3 -I -B -S "$D/schedule.py" register "$PB" "$OUT")
echo "$PIN"
python3 -I -B -S "$D/schedule.py" run "$PB" "$OUT" --pin "$PIN"
~~~

The driver hash is acf79ab42449cfec802abb7a583e6d0a65ccaa98249f3c189dba7956afa18a75. The generated control and candidate source identity is 7b9235a381dbd4030d89932ff39b959eeae385c22ca9ad6770b754257d29a55d.

Keep records/plan.json, samples.jsonl and clock.json. If interrupted, use seal to obtain the initial evidence digest from the remaining records and add --partial to replay. A missing closing clock or failed numerical gate never qualifies. Record prelaunch failures separately. Do not reuse an attempt.

~~~sh
python3 -I -B -S "$D/schedule.py" seal "$OUT" --pin "$PIN"
python3 -I -B -S "$D/schedule.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

Offline API is replay(out,pin,evidence,partial=False). Both complete and negative receipts bind the original raw bytes before translating one field name to the frozen replay parser.
