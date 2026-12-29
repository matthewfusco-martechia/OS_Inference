# Late prefill memory on the 32K tight path

This is an isolated, one-shot M5 Pro experiment. Can waiting for late GPU work to finish before leaving a chunk reduce the process high water? If so, must we also break the graph within each late chunk? The tested cadence is the **least frequent successful one of two**. It cannot identify the minimum number of waits or prove an allocation bound.

## Why this intervention

[diagnosis.py](diagnosis.py) replays the [sealed tight-01 records](../../docs/prefill/project-cycle2/evidence/tight-01/data) using [the original checker](../ProjectTightCache/study.py). The anchor is the turn offset from CLI entry plus time to the first ID. Native startup before entry is unknown. The two windows are (−8, −4.2) and (−4.2, 0) seconds relative to that anchor. Omitting the turn offset gives the same maxima on these four records.

| Original row | Question and pitch | Late increase in peak TOTAL dirty | Sampled process peak in bytes |
|---|---|---:|---:|
| 04 | Dictionary 33792 | 218.484375 MiB | 11,748,181,024 |
| 05 | Dictionary 32768 | 219.046875 MiB | 11,698,357,376 |
| 06 | Logbook 32768 | 219.046875 MiB | 11,691,132,080 |
| 07 | Logbook 33792 | 218.484375 MiB | 11,769,463,840 |

This localizes a repeatable increase to late prefill. The sampler cannot assign it to a single chunk, distinguish a live tensor from a cached buffer, or prove that a graph drain would remove it. The process estimate accounts for resident and mapped wired pages according to the parent. Neither dirty bytes nor the task footprint alone covers that estimate.

### Lifetime budget

* The [tight planner](../ProjectTightCache/geometry.py) charges all 40 layers and 32,768 rows at 46,080 bytes per row, or 1,440 MiB. There are 32,767 active rows at drain including 63 generated IDs fed back, with one row spare. The protected chat projection adds 112.5 MiB in the KV ledger, leaving 1,007.5 MiB at 2,560 MiB. The child has no real chat reservation, other agent or persistent state. A new request needs independent admission.
* The 16 balanced chunks are 15 × 2,044 and one × 2,043. The held token is processed separately for logits. On the 39 attention layers after chunk one, M5AttentionNext.convert writes dense BF16 K and V for all current and preceding rows. At chunk 16 that is 32,703 × 4,096 = 133,951,488 logical bytes per layer, including the current rows. Q being resident in the reduction does not eliminate the two dense converter outputs.
* At that final width the current K and V tensors alone represent 8,368,128 bytes, one hidden or query tensor 20,920,320 bytes and the fused activation 71,129,088 bytes. Each of these quantities describes an individual dispatch or tensor. Do not add them together, multiply a scratch size by 39, add mapped weights to measured RSS, or subtract nominal KV from an allocator observation. Dependencies, aliasing, fusion, queued tasks and pool reuse determine actual overlap. In particular a drain can increase peak memory by changing graph scheduling or reuse.
* The original M5Unified path builds the layer graph, schedules asyncEval(cache) and exits the chunk. The pinned MLXLMCommon PrefillParameters.forEachChunk invokes Memory.clearCache() **after** its body. Freeing reusable buffers cannot reclaim buffers still owned by an in-flight operation. MLX already throttles pending work. There is no new pool flush, peak reset or tensor readback in this overlay.

## Registered comparison

One binary uses the same observer, timing origin, tight claim, model, inputs, precision, layer sequence, forced 64 predictions, native lookahead and audit in every child. The only added execution switch is OS_CHUNK_DRAIN set by the collector. An unsupported request or missing switch fails in this isolated probe. Existing binaries and their fallback behavior are unchanged.

| Index | Question | Cadence | Added synchronous calls |
|---|---|---:|---:|
| 00, 01 | Dictionary | 0 then 1 | 0 then 9 |
| 02, 03 | Logbook | 1 then 0 | 9 then 0 |
| 04, 05 | Dictionary | 2 then 0 | 161 then 0 |
| 06, 07 | Logbook | 0 then 2 | 0 then 161 |

* 0 leaves the tight evaluation schedule intact. 1 waits on the submitted cache and synchronizes the MLX GPU stream at the end of chunks 8–16. This includes the boundary entering the last eight chunks.
* 2 adds a wait after each pair of completed layers in chunks 9–16. Each of 19 sites per chunk evaluates the existing hidden tensor and the original 12 cache arrays for those two layers, with an autorelease pool, then synchronizes the same stream. The final two layers, including the K/V-only final layer, are evaluated by the existing chunk exit. All original evaluation and dispatch counter checks remain in force.
* At all 186 sites, the receipt carries chunk and completed layers followed by wait indicator, begin, end of optional wait, end of counter reads, MLX active, cached and cumulative peak, then Mach current and peak footprint, current and peak resident bytes. Site 0 precedes the forward, 40 follows submission plus the optional wait, 41 follows the existing final cache evaluation and 42 follows the held token and full tensor evaluation. Each triple of timestamps is in nanoseconds relative to the original turn start. Sites in asynchronous arms identify host submission progress. Observed maxima are first-seen sites, not exact GPU allocation times. Full points are in each event's state.chunk_points, with column labels in plan.sites.
* The [original clocks](../ProjectTimedState/README.md) are unchanged. Every wait and counter read stays in time to the first callback. The wait sum includes useful execution and is not overhead. The signed candidate minus same-binary control TTFT and its percent are the observed tax. Observer allocations, elapsed counters and perturbation remain charged. No subtraction or comparison to a historical control for speed.
* Each pair must preserve all 64 archived predictions, post-decode prompt and full active digests for **both** tight-01 questions, 240 planes, cursor, counters and initial scores. Dictionary remains 0/8 and logbook 4/8. Both remain quality failures. Any identity, power, swap, sampling, clock, launch, peak or correctness failure stops further launches. A started index is never retried. Keep the recorded outcome even on failure.
* The original process cap is strictly below 12 GiB. For both questions a cadence must save at least 64 MiB in the parent sampled process peak, increase neither wait4 lifetime RSS nor the reported footprint peak, increase neither prefill task peak, and cost at most 3% in TTFT. Deltas are signed integer bytes and nanoseconds before any rounding. A comparative miss remains visible and does not prevent finishing the other planned pairs. An incomplete or failed set has no qualifying cadence. first_passing_cadence is a diagnostic only. No speed, quality, p95, scheduler, fallback, deployment or memory admission credit follows.

## Reproduction

From the research root, Python 3.10+ with the same [offline dependencies](../ProjectTimedState/README.md) and the sealed tight-01 data suffices. The optional last command also checks pinned static Swift sources and recipes in PB, in memory. No compiler is used.

~~~sh
R=Research/ProjectChunkDrain
python3 -I -B -S "$R/diagnosis.py"
python3 -I -B -S "$R/test_chunk.py" -v
python3 -I -B -S "$R/test_chunk.py" --sources "$PB" -v
~~~

Generated Swift inventory SHA-256 is 5c4d25bbe5744683d3c24ef2f17907292c3954de0a1515da852b4d927cbca6b1. Stage manifest SHA-256 is 0c372642578597cebfc62e2289de923c2ee18c74d51b44bbc25dc892d0441e7a. The source and build must match again on both sides of every launch. Keep the new registration pin and final evidence digest independently.

### Exclusive queue owner only

Use the registered [tight environment](../ProjectTightCache/README.md). PB, S, D and SEALED are absolute paths. S, D and SEALED must be new private directories under existing parents, outside PB. PY is the approved interpreter and LOCK the exclusive launcher. Retain AC power, 16 KiB pages, zero new swap-outs, 360 seconds per child, unchanged load checks, model and dictionary. Store logs and pins outside the new slots.

~~~sh
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
python3 -I -B -S "$R/stage.py" "$PB" --dry
python3 -I -B -S "$R/stage.py" "$PB" "$S"
bash "$LOCK" bash "$S/buildcd32.sh"
python3 -I -B -S "$R/stage.py" "$PB" "$S" --check
PIN=$(bash "$LOCK" "$PY" -I -B "$R/study.py" init "$D" --pbench "$PB" --slot "$S")
printf '%s\n' "$PIN" >"$D.pin"
for i in 0 1 2 3 4 5 6 7; do
  bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" --pbench "$PB" --slot "$S" --pin "$PIN" --index "$i" || break
done
python3 -I -B -S "$R/study.py" status "$D" --pin "$PIN"
~~~

After a complete set or terminal failure, preserve the report and take STAMP from its evidence field. Terminal failures return a nonzero status after writing the report. Compare replay byte for byte.

~~~sh
python3 -I -B -S "$R/study.py" seal "$D" --pin "$PIN" --out "$SEALED" >"$D.summary"
python3 -I -B -S "$R/study.py" replay "$SEALED" --pin "$PIN" --evidence "$STAMP" >"$D.replayed"
cmp "$D.summary" "$D.replayed"
~~~
