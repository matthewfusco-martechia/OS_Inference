# The second private callback

**Hold both 32K profiles.** There is a distinct cost after chat text first appears during a prompt interruption. A faster pickup alone cannot explain or remove it. A four-process observer could locate the delay within the first native command cycle. Keep the optional memory change disabled pending those measurements and an independent resource bound.

## Reproduce offline

Run from this folder in the reviewed checkout layout. Python uses only the standard library and public material in `../..`. No launcher or disk stager is included.

```sh
python3 -I -B -S test_budget.py -v
python3 -I -B -S audit.py | shasum -a 256
python3 -I -B -S stage.py | shasum -a 256
```

The two stdout digests including LF should be `38b6ffc79f63bea4dd23db6b9a774460a784e2ec4a041b6a3cc943f7118f61ad` and `d3c9e28915fb5464584a0c90120694943b7dc0356bb6e4ddca8a309590601f68`. The second covers all six original and generated source hashes and the template. Neither command emits prompt or predicted IDs. The CPU tests also use synthetic timestamps to exercise refusal.

[audit.py](audit.py) pins and invokes [WarmBreakdown replay](../../Research/WarmBreakdown/replay.py), [WarmCompletion](../../Review/Research/ProjectWarmCompletion/review.py) and [PollingWindow](../../Research/PollingWindow/audit.py). It requires the original registered reference controls, screen and tail links, exact original grades, published visibility checks, complete pairing, clock order, active identities, private admission, stop and resource checks. It relies on the original tokenizer-bound registration. Do not substitute another length, depth, precision or measurement cohort. A missing or changed source, unserved job, unverified answer, invalid stop or incomplete series invalidates the comparison. The caller must retain those outcomes separately, never drop a slow or failed observation.

## What the measurements establish

Each row below uses all 100 independent direct controls and all 100 matched loaded commands in that panel. All numbers are nearest-rank p95 milliseconds. Scheduled wait starts at the original deadline or callback signal, submitted wait at actual submission. Direct wait starts at direct submission in both comparisons. The stop endpoint is delivery of the natural stop to the client after six digits. Return includes drain and validation. Only first visibility was the original 1.10× timing gate. The same cutoff for completion and return is a diagnostic here.

| Phase and endpoint | Idle | Scheduled | Submitted | Counts over 1.10× idle, scheduled / submitted |
|---|---:|---:|---:|---:|
| Prompt first visible | 235.877041 | 294.660375 | 284.654875 | 66 / 55 |
| Prompt stop | 423.500875 | 560.273917 | 550.264208 | 57 / 45 |
| Prompt return | 457.557792 | 594.700250 | 584.690541 | 52 / 44 |
| Generation first visible | 235.135417 | 287.178750 | 287.169000 | 100 / 100 |
| Generation stop | 426.195708 | 470.763625 | 470.754042 | 13 / 13 |
| Generation return | 460.206208 | 505.552666 | 505.543083 | 5 / 5 |

Picking return alone would hide the generation visibility and stop misses. Both loaded panels had 200 correct completions in 300 attempts. A reproduced its original wrong answer on all 100 in each, B and chat were correct, and zero loaded triples qualified. All A work remains charged. Prompt and generation loaded service totaled 5,884.685 s and 5,841.349 s. The 200 loaded processes had no within-child swapouts. System swap counters rose between arms in three prompt pairs and one generation pair. No rows were removed. Required KV reached 1,793,064,960 B including the background reserve. Loaded sampled maxima were 11,341,007,080 and 11,765,385,616 B. The separate footprint, RSS and MLX maxima cannot be added or used to claim unmeasured headroom. Independent process pairs establish neither cancellation nor repeated-session throughput.

**New observation.** The 95th-ranked prompt first digit and stop are different observations, pairs 45 and 50. Pair 50 spent 111.495291 ms between callbacks one and two. All 41 loaded prompt first gaps above 80 ms were 105.464–133.770 ms, split 20/21 across launch orders. The other 59 were at most 35.385 ms. No such interval occurred among the 100 prompt direct controls or in any of the next 500 loaded prompt callback intervals. Generation had zero large loaded first gaps and one slow direct control, retained. Mean stop-to-return durations were 34.54 ms loaded versus 34.48 ms idle for prompt. Removing a speculative command after stop cannot recover the earlier gap.

Elapsed time from the preload's last token decision to the first callback is a **host proxy**, measured only with no intervening agent native decode. The two cutoffs and 80 ms classification were chosen after inspection. The observer never uses them to schedule work.

| Published group | Under 1.10 s | 1.10 s to under 1.20 s | At least 1.20 s |
|---|---:|---:|---:|
| 32K prompt loaded, gaps over 80 ms / total | 0/54 | 2/7 | 39/39 |
| Earlier 8K fine | 0/5 | none | 3/3 |
| Earlier 8K four | 0/5 | none | 3/3 |

At 32K, grouping instead by the completed layer at pickup gives 0/58 through layer 16, 3/4 at layer 17 and 38/38 after it. The earlier 8K polling comparison has neither a matched idle nor a p95. Its completion failure and increases of 98,058,168 B lifetime footprint and 376,832 B RSS stand. No 8K tail substitution is made. Layer depth, elapsed time, cache use and driver activity covary. No timestamp here measures physical weight eviction.

### What scheduling alone cannot establish

For every prompt pair, rerank the stop delay after each individual timing substitution below. Keep the original idle arms, sender lateness, slow controls, work and order intact. Never add marginal percentiles. These arithmetic tests earn no timing credit and assume every other duration stays fixed.

| Hypothetical change to loaded stop | Scheduled p95 ms and misses | Submitted p95 ms and misses |
|---|---:|---:|
| Zero all submitted-to-pickup wait | 532.702292 · 42 | 522.862333 · 42 |
| Replace callback 1→2 with the matching idle gap | 479.393668 · 31 | 469.383959 · 12 |
| Both | 444.591751 · 3 | 435.689293 · 2 |

The scheduled stop threshold is 465.850962 ms. Neither isolated substitution is sufficient. The first visible digit precedes any candidate improvement to callback 2. Keep the separate queue work and its original memory vetoes. Generation shows no corresponding loaded pattern.

## A narrow falsifier before any memory request

In the pinned [reader](../../Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift#L945) the 160-ID private turn bypasses dynamic decode. [Engine.cpp](../../Sources/OscillaEngine/Engine.cpp#L170) emits ID one, starts the backend, submits two predictions, waits for the first, then delivers ID two. [MetalBackend.mm](../../Sources/OscillaEngine/Metal/MetalBackend.mm#L236) wraps 240 private planes at begin. The two immutable weight wrappers in `files` already exist. On the observed seven-ID stop the native loop issues seven predictions, waits for six and drains one. Private active length is still 166 rows. No state or authorization changes are proposed.

[stage.py](stage.py) renders a reversible insertion in memory against exact public sources. `render()` returns a dict of relative paths and bytes. It verifies removal restores every source exactly. No materialization, compiler, SDK check, launch, input, release authority or trust in an environment variable is supplied.

1. Have the independent owner authenticate the source inventory, generated bytes, Release inputs, binary, checkpoint and both actual page-rounded mapping lengths. Require the original private warm owner, accepted migration, exclusive supervised AC/quiet slot, no pressure or swap, exact fixture and protocol including original ACK, private preload/reset, grants, held states, cancellation and late-service proofs. Require a new external registration and seal. The old study must stay untouched.
2. First build **only the clock variant** in isolation. Add `OS_PROJECT_CHAT_BUDGET` to the warm build's native defines, Swift and Clang importer. Leave `OS_PROJECT_CHAT_RESIDENCY` absent. Require deployment SDK and timing-field review. Verify that request mode is refused and no new Metal work, post-stop command or numerical change is introduced. Test pre-arm denial, failure after setup, alias identity, cancellation in the first callback and after four deliveries, revocation, unsupported hardware, missing device clocks and late arrival. No publication or retry for a failed chat. Retain the full attempt even on a missing marker.
3. With `OS_CHAT_BUDGET=trace`, ring two and the original 32K warm controls, run only four separately approved deadline calls at 638, 1240, 1240 and 638 ms in order. These were existing public deadlines. Capture the new `chat.weight_window` observation. Keep the original callbacks, stops, grants, prefill, resume and completion clocks in both arms. Use the same origin for all absolute `*_ns` ticks, including those in the marker. Verify the relation between native uptime and Swift clocks on the target. Keep both command duration fields as positive nanosecond **lengths**. They can overlap host time. Do not subtract device timestamps from Swift timestamps.
4. [envelope.py](envelope.py) provides `strip(event, arm, deadline, shards, preload_last_ns)`. It returns a fresh event without the observation plus a duration record. Pass that event through the unchanged warm validators with independently checked binary, clocks, original state, owner and expectations. Reject zero or crossed clocks. Both late controls must reproduce the gap at ≥80 ms, both early ones at ≤45 ms, with the corresponding ages outside the transition bin. `discriminate` requires ≥50 ms extra in **first commit plus wait** in each order and at most 10 ms extra in first command GPU duration. Stop on missing signal. A large cost in beginning the backend, constructing wrappers, preparing the second command, callback work or actual GPU execution calls for a different change. A passing discriminator would still leave driver work and unrelated host scheduling unresolved.

## Conditional intervention

Only after matching attribution and separate resource approval, consider adding native `OS_PROJECT_CHAT_RESIDENCY` and using `OS_CHAT_BUDGET=request` in the **same binary** as trace. [WeightWindow.mm.in](WeightWindow.mm.in) requests residency on exactly the two existing immutable checkpoint file buffers in one backend after the validated reset, before opening the sender. There is no speculative model invocation, additional copy, private pointer, data-dependent early stop or extra dispatch. It ends the request after the measured private drain, or on error, abort or backend destruction. Its metadata distinguishes request and end from a confirmed physical release. It never assigns memory credit. The setup is included in whole-process and service clocks. The comparison debits additional setup against user clocks as well. The control has no residency set.

A residency request can make a large previously reclaimable mapping costly on unified memory. Reject a missing disjoint device and process envelope before activation, including already mapped file storage, possible new resident pages, all retained and in-flight KV, foreground reserve, working buffers, allocator scratch, alias retirement and residency bookkeeping. Never assume the mapping contributes zero incremental residency. Fail closed on an unknown bound, unsupported API or missing witness. The public historical data cannot establish this bound. **The request is on hold.** No native compilation or behavior has been checked here.

If independently feasible, `schedule()` fixes 16 fresh command roles in four blocks with both deadlines and both orders, each including an independent matched direct control per arm. `evaluate` takes the 16 strictly replayed stripped duration records supplemented by the independent owner with `missed`, `swaps`, `within_and_between_stable`, `consumption_observed`, `replayed`, `exact_reference`, `control_grades`, `interrupted`, `sampled`, `footprint`, `rss`, `mlx`, `elapsed`, and loaded `agent_a`, `agent_b`, `agents_last`. Sizes are bytes. All durations are integer ns. Agent returns include time waiting from common enqueue. Last delivery uses the common clock. The consumption flag requires independently observed model/device control and lifecycle checks, including no unaudited allocation or live hold. Caller assertions alone cannot establish any of these facts.

Require two late transfers reducing the first gap by ≥50 ms to ≤50 ms and reducing the measured commit-plus-wait component by ≥40 ms. Require ≥40 ms savings to both stop and return on both origins after charging setup. Preserve every early control, idle delay, original 1.10× objective, background return, last ID, complete service and process time. Stop on any >1% direct or >3% loaded paired regression, rise in any idle or loaded monitored peak, missed poll, swap, breach of the 2,560 MiB KV cap or any process or MLX maximum ≥12 GiB. Failures remain failures. No replacement action, p95 or quality promotion follows from this screen. An all-correct separate profile, direct comparisons, tested release and cancellation, sustained arrivals and fresh 100-pair panels with both real clocks are necessary for a service claim.
