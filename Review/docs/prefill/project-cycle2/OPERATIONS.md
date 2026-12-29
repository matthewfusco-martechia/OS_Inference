# How we handled incomplete device runs

The [K32 diagnostic](excluded/diag-k32-01/plan.json) stopped at process 25. Two gaps of 2.469 s and 1.673 s exceeded the registered 1.5 s limit, despite all 71 polls returning. Preserve its 24 earlier processes, the rejected observation and seven unattempted indices. The [offline readback](../../../Research/ProjectPanelStop/README.md) requires the original collector to refuse exactly that trace. The first 12 pairs are descriptive only. Repeat the entire diagnostic in a separate folder with the same plan. Do not resume at the failed index or use confirmation data.

These trials ran locally on a shared M5 Pro. One heavy OS Inference job at a time can acquire the shared lock. Agent code reviews and model-free checks can proceed concurrently. Other software can still change resource use. We check external power, battery reserve, GPU activity, memory and more than 10 GiB of free storage. A quiet observation before launch does not establish constant conditions during a run.

## Attempts excluded from results

The [sustained 32K service trial](excluded/sustained-long-32704-01/plan.json) stopped on 29 December. The first run committed seven requests, cancelled one and matched all 123 callbacks. Three of three chats and two of four background tasks were correct. The original errors at background positions 0 and 2 remain. The collector reported a change in the system swap counter during the second process. Its start marker is spent. The collector produced no terminal receipt, so the count and cause of the change cannot be established from this record. The third process remains unattempted. Exclude all timings and do not treat this attempt as passing the sustained parent requirement. The private diagnostic stayed local. The [verifier](../../../Research/ProjectOutcomes/exclusions.py) replays the completed prefix against the registered 8K parent and confirms the missing comparison.

In the [32K receiver trial](excluded/recvdrain-32704-01/plan.json), the original control exceeded the strict 12 GiB limit by 7,965,168 bytes during the second agent’s private prompt. The [rejection check](../../../Research/ProjectReceiverDrain/refusal.py) authenticates the full 42-process parent, reproduces the original refusal and verifies 78 fresh samples. One was above the ceiling. The control originally returned a combined error for missing or repeated samples or a memory violation. The independently reconstructed peak isolates the cause. Keep the captured control outside all timings. The three remaining launches, including both cache-clearing attempts, were never started.

| Attempt | Why it stopped | Action |
| --- | --- | --- |
| `ac-01` | The first audit recorded 26% GPU activity before the measurement and lacked the full readiness history. | Keep the audit outside the timed panel. Require consecutive preflight observations through the first passing check and start a new registration at `ac-02`. |
| `mtx-01` | The launch specified the model through the wrong path for this frozen harness. | Preserve the failed launch. Register a clean run using the original relative checkpoint path at `mtx-02`. |
| `w-screen-8192-01` | The system swap-out count changed after the fifth launch started on 28 December at 16:55 UTC. Four earlier results replayed with 140 delivered IDs and eight active-state comparisons. | Exclude the entire timing comparison. Keep all markers. Use a fresh full schedule under `w-screen-8192-02` after the counter stabilized. |

The [8K background release](excluded/bg-8192-01/plan.json) began on 28 December. The collector stopped on the system-wide swap guard before acknowledgment. Its start marker and plan are preserved. Neither proves how far generation advanced. There is no event stream or usable host trace and no claim about the source of the swap. No predictions, slot checks or timings enter the scored results. Require a fresh process with the original inputs and additional stability checks before launch.

The [8K precommit screen](excluded/v-screen-8192-01/plan.json) requires all eight matched pairs to run in one bounded slot. The first two direct controls delivered both correct answers with 14 matching predictions, two matching active states and zero missed polls or swaps. The slot closed on the resource check before launching the third process. The guard does not identify which resource prevented that start. No busy arrival ran. Exclude this attempt and keep its two records together. A new trial must start from the first control.

The 32K handoff comparison at `t-edge-32704-01` also stopped at launch index 8 on a swap-out change. Its first eight results replayed with 448 matching delivered IDs and 24 active-state comparisons. They remain an incomplete study. The registration was `3f0b825985f5c41283cc6a4489289756e0e1c5fc8e5043a4ede246a1e696fbae`.

The fourth process of `reverse-k32-01` has an attempt receipt and no trace or result. The device subsequently slept and resumed on battery. The failure record alone cannot establish its cause. A separate replay of the completed prefix verified all 192 predictions against the initial screen. Its only completed pair was 8K, where the K32 wait was 12.62 seconds and the G64 wait was 9.86 seconds. Neither that pair nor the remaining single 32K observation enters the scored results. Any restart must use a new registration directory and the entire original sequence.

The second reverse attempt, `reverse-k32-02`, used the same registration. The third launch stopped at the shared timeout, swap and power guard. Only the first two 8K results replayed, with all 128 predictions matching their earlier anchors. K32 took 9.073 s and G64 took 9.066 s. The failed launch has an attempt receipt and no completed measurements. The exception does not distinguish the causes, so neither those two completed readings nor the interrupted launch receives credit.

[The third reverse attempt](excluded/reverse-k32-03/plan.json) stopped after the fourth launch started on 29 December at 02:07 UTC. Its shared timeout, swap and power guard fired. Neighboring device samples bracket a 188-page increase in the system-wide swap-out counter. That interval extends beyond the failed launch. There is no evidence identifying the responsible process or the exact guard condition. The 8K pair and the first 32K launch reproduced 192/192 archived predictions. K32 took 9.772 s at 8K and G64 took 11.412 s. Earlier excluded pairs were slower for K32. Preserve all three attempts separately. This series is paused. A favorable incomplete pair cannot reverse the original slowdown or qualify the reserved panel.

The prompt-only study `query-01` stopped at launch index 9 under the timeout, swap and power rule. The nine completed launches produced 576 predictions, four matched pairs and one unpaired restated request. The first dictionary question still failed. The edited logbook answer improved, but the separate unedited Elm restatement at index 8 changed one wrong answer to another. The matched original for Elm never completed here. Earlier answers are the only reference for that observation. Both the mandatory dictionary recovery and the rule against changing a miss were already violated. Retire this wording without a retry. None of the partial requests contributes to timing or quality totals.

The 8K shared-history and interruption screen `c-screen-8192-01` stopped during launch 36 of 42. The collector reported a system swap-out change. The marker establishes that the process was attempted. There is no result for that launch. [Replay of the completed prefix](../../../Research/ProjectCombinedStop/README.md) verifies 10 solo controls and 25 loaded sessions with 85 correct replies in total. Loaded sessions matched 1,575 delivered IDs and 75 active cache states against the controls. System swap-outs increased between some earlier launches, even though they remained unchanged within each of those processes. No timings from this interrupted schedule count toward eligibility. A new screen must begin with its own first control.

The 32K packed projection comparison stopped on launch 11. The wall clock advanced 446.71 s while the monotonic interval advanced 93.68 s, crossing a sleep window. The [first ten launches](excluded/p-packed-32704-01/plan.json) matched 462 predictions and 26 states, with 18 of 26 tasks correct. The incomplete trial contributes no speed result. The new registration starts at launch one with the identical plan. Unverified output and stderr stay private.

The optional stock kernel sweep launched on AC before sleep and resumed on battery. We stopped that process to release the GPU after 52 successful test cases. They carry no timing or acceptance credit. A new [91-test run](stock/data/suite.json) on AC completed with no failures or skips on 28 December. The guard confirmed power 161 times. The seven earlier strict steps completed separately.

The swap counter covers the whole Mac. It cannot identify which process caused an eviction. The zero-swap rule applies independently to each launch. Storage cleanup removed inactive local research compiler caches and verified temporary copies extracted for archive testing. Models, release products, applications, original archives and measurements remain intact.

### Registration hashes

* `recvdrain-32704-01` — `f4b96c37b39694300baa30f4b2147c395a8af80dd429b403e6abad170211cad5`

* `v-screen-8192-01` — `feaf06066453ed993a8c3dafb3eb9737297a912cc02b587feda201e0ebba64f5`

* `p-packed-32704-01` — `1226d2bae4e77c8059b96d1009f0dca007f50200dc8f18ce046cab9974d551da`

* `c-screen-8192-01` — `d10e79eb1081fb2f3e656e944deaf64ff4a2002d1a0fd140c5d265d39d485559`
* `query-01` — `4c88fb43b2bc435269911d181735689a771ed9310b78b2527642438b98ef7216`
* `ac-01` — `c2d8bfeb3610d9c85a53d6c2717de9949c6b7130bcb803271a3edf19c0ee0025`
* `mtx-01` — `cb353bb71cc16446d444846fbcc22bf01396a38addd9d33f749e1aa4bd3bc6a9`
* `w-screen-8192-01` — `30d4d100b17b228cbeb8f660738c26ecd329d0275975daa3538ce137fe380e8c`
* `reverse-k32-01`, `reverse-k32-02` and `reverse-k32-03` — `904d4659d0c369b03d378fdb7f5f50503a6ee7bc95087878f8b27a2ddd5e7582`

[Excluded records](exclusions.json) preserve registration and input hashes for each unscored attempt. [The verifier](../../../Research/ProjectOutcomes/exclusions.py) checks all stored files, each trailing attempt marker and the completed portions of interrupted comparisons. The underlying partial trials remain intact. The reasons observed outside the stored records are operator notes. The stock correctness suite has its own logs and never contributes timings to the catalog.

## Completed checks with failures

The [ordinary aligned comparison](aligned/verified.json) returned a failing status after all 33 processes. A shared power monitor initially called any nonzero child exit a kernel-suite failure. In this case the aligned comparison report and final sidecar entry were complete and replayed. Both the 16K speed miss and the 424 ms follow-up stand. The power monitor now identifies the command and reports its exit code. The separate kernel-only suite completed successfully.

Twelve pre-process GPU snapshots in the aligned comparison exceeded 15%. They are recorded observations from inside the stock runner. The lock checks the device before granting the full comparison. It cannot guarantee idle conditions across all 33 processes. Neither the stock script nor the independent audit removes these observations. The queue’s 10 GiB storage reserve paused admissions again after the comparison. Further cleanup was limited to inactive, ignored compiler caches in the finished standard build and earlier Qwen and Inkling research trees.

## Gaps between pairs

An earlier launcher edit interrupted the 32K warm screen after four completed measurements. The 32K transition comparison also stopped between measurements. The partial records replayed before continuing from the first unused index. The first 8K warm screen and 32K resident attention screen both encountered preflight refusals. No launch with an existing start marker was repeated inside a registration.

The [sender step](../../../scripts/project/pair_step.py) invokes the paired launcher in the exclusive queue. When the device state changes before a launch, it can return the unstarted portion of the pair to the standard queue. The [matched launcher](../../../scripts/project/matched_pair.sh) keeps the paired K32 Metal, format and crossed logbook tests adjacent. It refuses confirmation plans. The private evaluation study has one bounded slot per size.

The [report](index.html) exposes long gaps, order effects and adverse results. A gap falls outside the service timer. It can change temperature and available resources and weaken a comparison. The K32 reverse test keeps its original per-index launcher for consistency. Every phase preserves the original scoring and the previously defined thresholds.

## Scope of the evidence

Only complete captures and explicitly failed quality checks enter the [catalog](catalog.json). Time to a prepared first ID excludes launch, file access, tokenization and display. End-to-end results for a foreground turn and the last background output use separate clocks. No inferred speedup from a component test counts toward the new-document target.
