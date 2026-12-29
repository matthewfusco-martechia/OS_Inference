# Fresh G64 reservation check

The two private [TimedState](../ProjectTimedState/README.md) readers keep their original projections, prompt chunks, attention, cache precision, model, callbacks and forced 64 predictions. The only allocation change is to drop the 1,024 growth rows on a verified, empty, one-turn reader. Each length uses one new binary for **both** arms, in separate processes. The probe never enters a project or persistent session.

| Prompt | Route | Stock → tight rows | Allocated bytes, stock → tight | Active bytes | Remaining rows |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,192 | m5extended | 9,728 → 8,704 | 448,266,240 → 401,080,320 | 380,390,400 | 449 |
| 32,704 | m5attnl | 33,792 → 32,768 | 1,557,135,360 → 1,509,949,440 | 1,509,903,360 | 1 |

**45 MiB per request is a logical capacity difference.** The report separately gives paired differences in sampled peak, lifetime RSS and reported footprint peak. Process memory, between-sample spikes and performance are unproven. No run grants adaptive dispatch, timing credit, release authority or changes a policy. As a separate budget check, preserve the [existing allowance](../ProjectRestoreBudget/budget.py) of 2,560 rows for foreground chat under 2,560 MiB KV. Totals including that 112.5 MiB are 540 → 495 MiB and 1,597.5 → 1,552.5 MiB. No chat is allocated here. The [project budget](../../Sources/OscillaEngine/ProjectBudget.cpp) already rounds an independent tail this way.

## Bounds and enforcement

* The runner supplies OS_TIGHT_CACHE. Missing or 0 explicitly selects stock. Only 1 with the exact arm, prompt IDs, geometry, 64 predictions, page size, zero reuse and zero previous storage can select tight. The reader spends this permission once. A rejected claim runs the original reservation, records decision 2 (stock bypass) and cannot count as a successful pair. An unrecognized flag also records request 2. The original TimedState allowlist rejects unsupported commands, profiles and prompts before setup. A failure after reservation stops without retry.
* Each G64 row is 40 layers × 8 heads × 2 × (64 + 4 + 4) = 46,080 bytes. A complete metadata plane is 32 bytes per physical row, so a 16 KiB page requires 512-row pitch alignment. Before the native call, the reader checks all 240 actual borrowed bases and lengths, extents, page alignment and disjoint ranges. The original observer rechecks type, physical strides and identity after drain. Individual head starts need no independent Metal mapping.
* MLX consumes n−1 rows in balanced chunks then the held final row. Quantized updates grow only above physical capacity. Resident history uses the true pitch and accepts equality at n+64. The [native guard](../../Sources/OscillaEngine/Engine.cpp) requires the full n+64 even though only 63 IDs feed back. Two commands can be queued, each with its own slot in a ring of three. Their writes stop at n+62, and causal reads end at that same inclusive position. The observed prompt and native offsets must be n and n+63. Tests check that boundary for generic and grouped reads. Optional matching source snapshots establish source compatibility. The private build binds the actual objects separately by digest.
* **Counterexample.** A second prompt of n+512 including the previous reply, plus 64 new IDs, still fits stock. The smaller capacity would force growth to 10,240 or 34,304 rows under the original rule, retaining 22.5 MiB *more* than stock. Keeping n+63 rows adds 760,780,800 or 3,019,806,720 logical read-plus-write bytes. Neither physical traffic nor a transient peak follows from that figure.

## CPU checks

Run at the research root. PB is the original frozen pbench. KV points to the approved MLXLMCommon KVCache.swift snapshot. Only the optional third command and inventory dry run need the private dependencies.

~~~sh
R=Research/ProjectTightCache
python3 -I -B -S "$R/geometry.py"
python3 -I -B -S "$R/test_tight.py" -v
python3 -I -B -S "$R/test_tight.py" --sources "$PB" --engine Sources/OscillaEngine --cache "$KV" -v
python3 -I -B -S "$R/stage.py" "$PB" --dry
~~~

Expected stage SHA-256 is 9c03754e973c720691d949a637a4daf40a357645471419d66c5d132b9d0476c2. Generated Swift inventory SHA-256 is d840cc016436b8bb74eaf19c39f704d25b9095d5483fce9fc35694a904619f4f.

## Private queue owner only

Use the [TimedState environment and safeguards](../ProjectTimedState/README.md), including absolute paths, approved PY, OSCILLA_MODEL_DIR, AC power, M5 Pro, 16 KiB pages, zero new swap-outs, process peaks below 12 GiB and a 360-second deadline per process. LOCK is the exclusive launcher. S, D and SEALED are new private locations outside PB, with existing parents. Keep logs outside them.

~~~sh
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
python3 -I -B -S "$R/stage.py" "$PB" "$S"
bash "$LOCK" bash "$S/buildtc8.sh"
bash "$LOCK" bash "$S/buildtc32.sh"
python3 -I -B -S "$R/stage.py" "$PB" "$S" --check
PIN=$(bash "$LOCK" "$PY" -I -B "$R/study.py" init "$D" --pbench "$PB" --slot "$S")
printf '%s\n' "$PIN" >"$D.pin"
for i in 0 1 2 3; do
  bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" --pbench "$PB" --slot "$S" --pin "$PIN" --index "$i" || break
done
python3 -I -B -S "$R/study.py" status "$D" --pin "$PIN"
~~~

Continue only after verified=4 and failure=null. At both lengths run dictionary stock/tight, logbook tight/stock. Each must preserve all 64 archived current IDs, scores and dispatch counters, including the 8/8, 7/8, 0/8 and 4/8 outcomes. Each pair must also match the post-drain hashes over the prompt and the entire active prefix, skipping all unused rows at the actual pitch. Only dictionary has a historical prompt-state anchor. A started attempt cannot be repeated. Stop on failure and seal any recorded terminal outcome.

~~~sh
for i in 4 5 6 7; do
  bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" --pbench "$PB" --slot "$S" --pin "$PIN" --index "$i" || break
done
python3 -I -B -S "$R/study.py" seal "$D" --pin "$PIN" --out "$SEALED" >"$D.summary"
~~~

Save the evidence field independently as STAMP. Replay uses the verified TimedState dependencies and AC-02 archive without model or device access. An adverse result returns 1 even when reproduced.

~~~sh
python3 -I -B -S "$R/study.py" replay "$SEALED" --pin "$PIN" --evidence "$STAMP" >"$D.replayed"
cmp "$D.summary" "$D.replayed"
~~~
