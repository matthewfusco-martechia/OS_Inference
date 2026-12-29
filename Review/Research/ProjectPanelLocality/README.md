# Test the layout of the compressed weights before changing the reader

**[Decision on the M5 Pro](../../docs/prefill/project-cycle2/evidence/locality-01/verified.json) · retire both lengths.** All 84 FP32 products and 1,200 BF16 results matched. Mean weighted savings were below both minima. The reverse order lost at both lengths. No application or whole-request speedup was measured.

| Input | Resident change in time | Original first | Tiles first | One reorder | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| 8K | −0.75% | −2.67% | +1.02% | 307.20 ms | Retire |
| 32K | −1.23% | −3.05% | +0.43% | 315.36 ms | Retire |

Both orders are included. The pooled medians won all six shapes at each length. None of the 120 allocation-growth readings per length was below the nominal output size. A single observation block cannot distinguish order effects from changes in load or clock rate.

This is a single isolated M5 Pro test of the [panel locality hypothesis](../ProjectFreshArchitecture/README.md). A is the frozen packed 8K and fused 32K path. B places 64 rows of 32 code bytes beside their 64 scale/bias pairs for each K64 step. At 32K the gate and up panels contain 32 rows each. Every tile is 2,304 bytes. No dequantized tensor is stored and no product changes its reduction order.

The stager reads the five frozen Swift sources from private pbench and checks that the short and long packed headers agree. It derives the candidate only there. Both original decode bodies, the two 64 × 72 scratch banks, K16 steps, tails, thread barriers, activation and grid order remain identical. The two lanes per source row still load the same metadata twice. Their addresses change. No request, attention, logits, KV or fallback path is installed.

## Frozen procedure

1. Require the original 48 GiB Apple M5 Pro, AC power, the two queue flags, the original executable inputs and all ten AC-02 checkpoint input digests before and after the run. Reject any swap-out delta, interruption or changed input. Only the run command reads the checkpoint.
2. Measure one pass of each format over 39 real layers. Warm each format on layer 0, then alternate which format goes first by layer. Keep only one extra layer at once. The host clock includes graph setup, all rearrangement kernels and GPU completion. A separate CPU inverse compares every code byte and both raw BF16 coefficient words, including signed zeros, for every produced tensor. Report both times. Warmups include first use of each writer. The second format reuses the plain writer.
3. Compare layers 0, 19 and 38 at 2,048/2,047 and 2,044/2,043 rows. Rebuild and verify each candidate layout before the pairs. Use the pinned seeded BF16 activations and real weights. Reference gate, up, activation and dependent down outputs come from the full FFN control in mtx-02. Q, O, K and V use the original matrix probes' shared synthetic input and hashes. Q at 8K and O at 32K keep the original plain loader. The others retain the local vector path. This measures a projection bundle, without actual attention linking Q and O.
4. Independently compare every final FP32 accumulator against a packed-order FP32 diagnostic on all seven products and check its BF16 cast against MLX. Long fused gate/up exposes both FP32 products in a separate instrumented call before the original SwiGLU. The timed path has no FP32 diagnostic stores. Compare every materialized BF16 result of both warm and measured calls against the archived MLX oracles. A single disagreement, missing shape or failed guard stops the trial. A complete run checks 84 FP32 product arrays and 1,200 BF16 output arrays.
5. Time from graph construction through synchronized completion. Both arms have resident inputs. Warm AB then measure AB BA BA AB per shape, first all seven roles and then FFN alone. Preserve the two calls' outputs until both clocks stop. Check them outside timing. The standalone FFN series has no independent advancement gate and its time is never added to the seven-role bundle.

## Decision

Both lengths require global exactness. For each length separately, use a 3:1 or 15:1 weighted sum of full and tail medians across all three layers. Require at least 3.72% or 4.99% lower seven-role time, improvements within both AB and BA orders, four of six shape wins including two of three full shapes and no higher maximum timed MLX growth for any primary shape including warmups. Stop a failing length even if a secondary measurement wins.

A pass establishes only a resident-layout signal. Apply the relative change to the earlier exclusive projection intervals scaled to AC-02. Report four distinct sensitivities for 3% of current TTFT. These charge zero, one warmed reorder, one warmed reorder plus its CPU verification, or one warmed reorder per chunk. Short standalone activation stays outside the transferred projection intervals, which is conservative if unchanged. Reusing one reorder across chunks would require a different execution or storage strategy. Conversion excludes file reads, model initialization, checkpoint hashing, first use, and restoration for fallback or decode. Report JIT-inclusive first-layer warmups separately.

A second complete layout needs 7,245,987,840 bytes, exceeding both sampled headrooms. One extra layer needs 185,794,560 bytes. Each pass logically reads and writes 14,491,975,680 bytes in total. The benchmark records MLX growth above already resident inputs for each timed call, and above the original weights for conversion. No process footprint or physical bandwidth claim follows. Every report sets reader authorization and release eligibility to false. Even a fast result needs a viable single-copy representation, charged transitions, paired zero-reuse requests, all IDs and active cache bytes, original quality scoring, peak, swap and fallback checks.

## Separate allocation review

The [secondary checker](allocations.py) compares net MLX growth with nominal bytes for every returned BF16 array. The full seven-role cases retain 285,212,672 bytes at 2,048 rows and 142,327,808 bytes at 2,044 rows. The checker covers both arms, both timed groups, both widths, every warm call and all repetitions. A smaller delta could include another buffer being freed. Flag it for reconciliation and hold any memory conclusion without changing the original comparison or reclassifying it as a measurement of physical memory.

## Reproduce

Use Python 3 standard library. In the research checkout, the optional parent argument validates the generated sources in memory. No checkpoint, native build, device or stage writes are involved.

~~~sh
D="$PWD/Research/ProjectPanelLocality"
python3 -I -B -S "$D/test_probe.py" --parent "$PBENCH"
~~~

Only the coordinator may run the next block under the exclusive AC queue. Both OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE must already be 1. Supply absolute D and a fresh absolute OUT. The panellocality directory must be absent. Native timeout is 600 seconds. Hash checks run outside that interval.

~~~sh
set -eu
cd "$PBENCH"
test "$(python3 -I -B -S "$D/probe.py" stage .)" = 42f132f5b83c14703c70058aa1830bfdd62c7fca42f7e583bb7284e602b2fd41
bash panellocality/build.sh
PIN=$(python3 -I -B -S "$D/probe.py" register . "$OUT")
echo "$PIN"
OSCILLA_MODEL_DIR=../qwen/profile python3 -I -B -S "$D/probe.py" run . "$OUT" --pin "$PIN"
~~~

Retain the registration PIN and evidence_sha256 separately. Replay only the three records files (plan.json, samples.jsonl and clock.json). An interrupted or inexact run cannot produce a passing receipt. Keep any failed stage intact.

~~~sh
python3 -I -B -S "$D/probe.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

The Python API is replay(out,pin,evidence=None). Offline replay uses the frozen [producer dependencies](../ProjectProducers/README.md), AC-02 plan and [panel budget inputs](../ProjectFreshArchitecture/panels.py). Driver SHA-256 is b5a305ad9287709af0c4afe5dd34e2ee9d16fc06f75e2917afe9b776914f07d9. Generated PanelSource.swift SHA-256 is 56dcae76bb5d058967acedc274329a0ec1ba66a28c6c86df2ee0fae6f89a169d.
