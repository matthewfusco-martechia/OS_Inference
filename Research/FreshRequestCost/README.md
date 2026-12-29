# Fresh request cost through a correct stop

**Keep the reference available. Test the existing K32 native prefill path through natural completion before changing routing.** In three of four 32K pairs both arms answered correctly. In each of those three, native's entire forced run through observed process exit took less time than reference took to generate its first ID after preparation. The margins were 1.949 s, 2.837 s and 1.444 s. Both arms gave the wrong logbook answer on the fourth pair.

This is a comparison of **elapsed durations from separate launches**. It puts the first internal stop inside a conservative interval. The archive lacks a host receipt time for that stop. It cannot establish natural answer latency, actual display time or a winner.

## Reproduce

Run at the repository root with Python 3.10+ and the published Review folder.

~~~sh
D=Research/FreshRequestCost
python3 -I -B -S "$D/test_cost.py" -v
python3 -I -B -S "$D/cost.py" --summary
python3 -I -B -S "$D/cost.py" | shasum -a 256
~~~

The full report digest is `71fb6ed0b1475c8d32009bb9f62dbb2970913f3b1742896c821227f677b4d066`. It includes every process, each pair's index order, clocks in integer nanoseconds, field and strict results, audit grouping and memory observations. The compact view gives seconds for all-slot means. The [reader](cost.py) uses the standard library, the pinned indices and their complete public packages. Pass `--bank PATH` to select a separate copy of those same three packages. No model, tokenizer, unseen document, process launcher or device code is needed.

## What changed the request cost?

The sealed controls used Apple M5 Pro, 48 GiB, OS 27.2, AC, aligned Qwen3-14B affine4, zero reused IDs and forced greedy generation to 64 IDs. G64 has 64-channel key and value groups. K32 changes only the key group size to 32 in the width comparison. Widths use distinct numerical profiles. Route comparisons hold the width fixed.

| Independent registration and arm | Correct stops | First ID | First text | Generation 2–64 | Outside forced | Process |
|---|---:|---:|---:|---:|---:|---:|
| [Width](../../Review/docs/prefill/project-cycle2/evidence/k32-02/index.json), 8K G64 | 1/1 | 9.601 | 9.601 | 2.460 | 0.301 | 12.361 |
| Width, 8K K32 | 1/1 | 10.629 | 10.629 | 2.497 | 1.702 | 14.829 |
| Width, 32K G64 | 4/8 | 52.724 | 52.725 | 2.935 | 0.325 | 55.984 |
| Width, 32K K32 | 7/8 | 50.944 | 50.945 | 2.825 | 0.262 | 54.032 |
| [8K controls](../../Review/docs/prefill/project-cycle2/evidence/control8k-01/index.json), G64 reference | 4/4 | 9.069 | 9.069 | 2.230 | 0.264 | 11.563 |
| 8K controls, G64 packed | 4/4 | 8.256 | 8.256 | 2.228 | 0.282 | 10.766 |
| 8K controls, K32 reference | 4/4 | 9.142 | 9.142 | 2.237 | 0.233 | 11.612 |
| 8K controls, K32 packed | 4/4 | 8.068 | 8.068 | 2.242 | 0.260 | 10.569 |
| [Fast-02](../../Review/docs/prefill/project-cycle2/evidence/fast-k32-02/index.json), 32K K32 reference | 3/4 | 50.534 | 50.534 | 2.816 | 0.310 | 53.661 |
| Fast-02, 32K K32 native | 3/4 | 45.381 | 45.382 | 2.817 | 0.292 | 48.490 |

Means include every timed request in each arm. First text is an overlapping child timestamp. First ID + generation + outside forced gives process elapsed, subject to rounding.

* **Width.** The first noncompleting pair is the archive dictionary at slots 10–11. G64 fails there, runs out of IDs on the archive logbook, and misses two more questions. K32 misses the logbook. Report all 28/48 and 47/48 individual fields respectively. Of a total 14.240 s difference in 32K first IDs, 12.214 s (85.8%) comes from the chat pair with an incorrect G64 reply. Every pair correct on both widths has overlapping stop intervals. Quality improved on these seen inputs. No independent speed conclusion follows.
* **8K.** The four-cell order control repeats one baseline document. Compare A/C and B/D for widths, A/B and C/D for projection paths. Each cell appears once per ordinal position. These are four views of the same 16 timed processes. Packed projections saved 0.796 s and 1.043 s of process time at fixed G64 and K32 respectively. Neither width shows disjoint correct-stop intervals for a paired request. Recorded session initialization averaged 0.138–0.157 s across cells. The earlier single-pair slowdown remains visible.
* **32K.** The K32 native schedule reduced all-slot mean process time by 5.171 s within Fast-02. Prepared first ID accounts for 5.153 s of that difference. Generation changed by less than 1 ms. Even eliminating the reference's entire outside-forced interval would remove only 0.310 s on average. The two agents share a document prefix but every launch starts fresh. Each question has one timing pair, without a reversal on that same question. Detached audits supply no extra timing pairs.

## What can be inferred

The additional test asks **by what elapsed budget could at least k of the scheduled requests have produced their first correct stop?** In forced runs, take a lower endpoint at the child's first ID plus any documented entry-to-turn charge, and an upper endpoint at the supervisor's full observed process duration. The process starts before child entry, and the internal stop occurs before exit. Sorting the lower endpoints and the upper endpoints independently bounds the kth completion time. Every wrong, capped, failed or deferred slot keeps its place in the denominator and earns no completion. Unknown or unattained coverage stays null. These are finite-panel counts, not estimates of population percentiles.

For Fast-02, two correct stops out of four fall within **50.155–53.324 s** on reference and **44.197–47.318 s** on native. Neither reaches four. A pair's interval for control minus alternative is [control lower − alternative upper, control upper − alternative lower]. It is withheld unless both are correct with an actual stop. For example, the incorrect logbook contributes its entire duration and zero paired timing credit. The selection and timing flags always remain false.

The [parent collector](../../Review/Research/ProjectFastK32Check/launch.py#L80) measures launch through observed exit, excluding preflight and postflight. Generation 2–64 is the entire recorded 63-interval span recovered from the rate. No partial span is assigned to a stop. The unclassified residual includes any load, setup, teardown, observer lag and uninstrumented work. The [8K clock overlay](../../Review/Research/ProjectControl8K/stage.py#L145) additionally measures session construction within entry-to-turn. Subtracting the latter and ID64-to-return from the residual leaves the interval outside entry-to-return. Separate launch and unload durations remain unknown.

All 42 timed and 12 detached-audit processes remain in the detailed report. Same-width transfers check all forced IDs and the two detached active-state roots, never equating different cache formats. The width screen has no active-state receipt. Audits remain separate, with their process costs and no completion credit. Peak samples, process counters, allocated KV, and confirmed missed exit polls stay distinct. Samples remained below 12 GiB with no recorded swap-out increments. They cannot prove a continuous memory bound. No complete fallback count was recorded.

## Additional natural-stop check

Only after independent replay and publication of [K32Completion](../../Review/Research/ProjectK32Completion/README.md), pass the package containing index.json, verified.json, summary.json and data/, with the externally trusted digest of index.json.

~~~sh
python3 -I -B -S "$D/cost.py" --completion "$PUBLICATION" "$INDEX_SHA256" --summary
~~~

This input is optional and has **no measured entry here**. The adapter checks publication identity, study and stage hashes, Fast-02 per-question anchors, fresh geometry, exact stop prefix and score, order, active-state root agreement, resource guards, outer exits, and clock joins. Launch-to-stop is the first ordinary stop received by the host. First visible text uses the host's rendered prefix. GO-to-stop, internal first ID and native drain have different origins. State hashing occurs after generation. Process and supervision include overlapping work, including the audit. Do not sum them. A failed panel retains known attempt costs and every deferred request. Incomplete totals stay null.

The authoritative parent still owns tokenizer scoring, raw trace validation and attestation of the device and guard. Hashes supplied by the analyst alone give no authority. The adapter never joins timestamps between registrations. In particular a different G64 natural session cannot answer the direct width question. A matched, reversed-order natural panel must preserve each width's own controls, all failures and the memory gates before making a new comparison.
