# Shared histories and interruptible chat

[Combined pilot](../Review/Research/ProjectCombinedCheck/README.md) · [Admission accounting](../Review/Research/ProjectAdmissionReview/README.md) · [Latency analysis](../Review/Research/ProjectWarmReview/README.md)

One 8K synthetic workload shared 6,144 public tokens. Retained history fell from 787.5 to 517.5 MiB. With foreground priority the last output arrived in 14.57 seconds versus 20.82 seconds serially. All three replies were correct.

At 32K, two independent histories exceeded the cache budget and one agent returned an incorrect reference answer. Keep the two-agent limit and measure admission, failures and delayed work explicitly. The pilot cannot establish tail latency. Require 100 matched busy and idle arrivals per condition before judging the 1.10× p95 target.

## Interrupted 8K comparison

The [extended screen](../Review/Research/ProjectCombinedStop/README.md) stopped on a system swap-out change during launch 36 of 42. Ten fresh controls and 25 loaded sessions had finished. The original verifier reproduced 85 correct answers and matched all 1,575 delivered IDs and 75 active states from the loaded sessions to the controls. The 36th process has only a start marker. The whole attempt is excluded from timing and release decisions. Any new screen starts with all controls.

## Who waits under a different order?

In the [32K planning exercise](../Review/Research/ProjectCompatibleOrder/README.md), the native C++ admission code and Python ledger agreed on 1,024 simulated pairs. On the two recorded 32K layouts, planned deferrals dropped from six to three and five to three. Keeping arrival order at 8K was the right choice for this policy. Deferrals can move to different requests. A previously admitted ticket would wait in 29 of 32 tested orderings in the ticket layout and 12 of 32 with notes.

The [opt-in Swift operation](../Review/Research/ProjectBackgroundRelease/README.md) requires explicit host approval and rejects stale state. With simulated contents it preserved private chat while releasing the background agents and mapping. The original entry checks also reject use on a bound live inbox. The combined reader passed full type checking both ways. Model state and user-visible delay remain open. Keep both changes experimental. The [preflight](../Review/Research/ProjectStableScreen/README.md) protects the fresh 8K screen without changing its scoring.

## A second read with private chat still open

The [release test](../Review/Research/ProjectBackgroundCheck/README.md) retires both completed background slots with their owner's consent. Changing a slot invalidates the old ticket even when the new content matches. A separate [continuation experiment](../Review/Research/ProjectRetainedChat/README.md) checks a single-use permit for another pair while the private slot remains. The ordinary combined reader still requires empty slots.

The isolated release reader compiled. The extracted Swift test passed with inert cache entries. The [offline checker](../Review/Research/ProjectRetainedCheck/README.md) verified four synthetic scenarios and failed closed on altered state, clocks, permissions and cancellation records. A successful device release must precede the continuation tests. This milestone establishes the test contract only. It grants no model, process-memory, latency or release credit.

## Isolated release requires a quiet host

The first 8K attempt stopped during service on a system swap counter change. The [start marker](../Review/docs/prefill/project-cycle2/excluded/bg-8192-01/started) and [plan](../Review/docs/prefill/project-cycle2/excluded/bg-8192-01/plan.json) establish that it started. No complete service record or score survived. The event does not identify the process that caused the change.

The [guard](../Review/Research/ProjectStableScreen/README.md) now checks 12 quiet seconds while holding the shared lock, rechecks readiness, then launches the original probe with its original memory and swap conditions. Only a preflight refusal without a start can return to the queue. A fresh attempt has its own directory and stamp even if the deterministic plan repeats. Keep the experiment disabled and wait for an independently replayable control before testing interruptions.

## A sender must belong to the current service window

A [Swift CPU fixture](../Review/Research/ProjectInboxRetirement/README.md) reproduced an old sender entering a second window when a test host reused an idle inbox. The alternative requires all three successful grants to remain current and retires the old inbox before exposing the new one under the reader lock. An old detached sender was denied. A newly granted one delivered its answer. Revoking and reissuing a grant between preparation and approval prevented the transition. Cancellation kept the approved chat slot intact.

The [fixture receipt](../Review/Research/ProjectInboxRetirement/report.json) covers controlled interleavings and stand-in branches only. To reproduce it here use `D=Review/Research/ProjectInboxRetirement` and `S=.` with the four pinned native inputs. The shared review snapshot by itself does not include this sender variant. [Supplementary checks](../Review/Research/ProjectReleaseReview/README.md) now verify visibility within the first callback and nondecreasing MLX peak readings in completion order. Neither test establishes memory erasure, a performance gain or approval to enable live transitions.

## 8K cancellation and receiver failure with a loaded model

[Three synthetic requests in separate M5 processes](../Review/docs/prefill/project-cycle2/evidence/sender-contract-8192-01/verified.json) exercised a detached sender at agent A's eighth callback. A resumed and agent B finished in all three. The engine matched all 168 expected agent IDs and all six active states. Only the completed private reply committed. The cancelled chat and failed consumer each saw four partial deliveries and left the private slot empty.

The highest of 99 process samples was 9.50 GiB with no missing polls or observed swap-outs. Sampling can miss a brief peak. The forced pause at delivery four makes this a correctness check only. Keep this opt-in and test the 32K counterpart separately. An incorrect answer still fails its task when the cache and IDs match the reference.

## Detecting stale private history

The [distinct chat experiment](../Review/Research/ProjectDistinctChatCheck/README.md) changes six ticket digits near the start of a 128-token prompt. Each ticket must produce the right six digits, stop naturally and produce its own distinct cache digest before we can test an interruption. The two tickets use the same amount of memory, so equal allocation sizes cannot hide stale answers.

The new checks cover the six-process sequence, including cancellation of the chat or the background agent. A complete device run must account for 467 IDs, including partial output. Only synthetic checks have passed so far. Device testing requires a verified background release and all four same-prompt controls. No release behavior changes.

## Releasing agent history while chat survives

The [8K device check](../Review/docs/prefill/project-cycle2/evidence/bg-8192-02/verified.json) retained 22.5 MiB in a private chat after releasing 495 MiB of agent cache. All five replies, 98 IDs and 18 slot checks matched. A new agent read reused zero tokens. This tests logical state and allocation.

On the [32K warm screen](../Review/docs/prefill/project-cycle2/evidence/w-screen-32704-01/verified.json), reducing generation depth to one brought the mean wait to visible chat text from 362.67 to 310.06 ms. It won four of four pairs. Keep depth two during prompt processing. The first agent still failed its question in every busy run, although all 16 chats were correct. The larger matched trials must establish tail latency separately.

The [paid restart review](../Review/Research/ProjectReopenCost/README.md) charges for the first save. In the v9 midpoint edit test one return cost an extra 1.40 s at 8K and saved 14.00 s at 32K. Keep storage opt-in and experimental. The larger v9 study missed its memory and answer gates.

## Interruptions and reversed ownership

[Reversed K32 ownership](../Review/Research/ProjectSharedReceiverCheck/README.md) requires the complete shared-reader result before either agent receives the other's public rows. A and B begin their answers with the same four IDs. Slot identity, the producer and chat digests, and a correct complete retry must also match.

The [delayed chat test](../Review/Research/ProjectDecodeYield/README.md) compares two single-step G64 decoders in an isolated build. The candidate drains work after every ten layers and can yield to chat before producing the next ID. To count a win, both receipts must fall within the corresponding interval from observed submission to completion. Keep late arrivals in the averages. The mock verified 54 schedules, six aborted continuations, six device failures and six invalid boundaries. These source checks grant no device speed, quality or release credit.

## 8K agent generation with private chat

The [complete 16-process repeat](../Review/docs/prefill/project-cycle2/evidence/w-screen-8192-02/verified.json) matched 784 delivered predictions, 40 active histories and all 40 correct turns. Peak sampled memory was 9.51 GiB with no swap-outs or missed polls. The first attempt stopped on a swap-out and remains excluded.

One pending step won all four generation pairs. Visible chat averaged 238.09 ms against 346.30 ms at depth two. Queueing accounted for 60.79 ms of the 108.21 ms difference. The remaining interval varied after pickup. Keep depth two for prompt arrivals and use depth one for generation in the larger matched comparisons. The small screen does not establish the p95 target.

## Failures during a private answer and late requests

In the [32K fault probe](../Review/docs/prefill/project-cycle2/evidence/sender-contract-32704-01/verified.json), A resumed and B completed after ordinary service, cancellation and a simulated consumer error. The loaded agents matched 147 predictions and six active states. Both interrupted chats left the private slot empty. All three A answers repeated a known task error. The largest of 262 samples was 10.90 GiB, with no missed polls or swap-outs.

The [8K single-use handoff](../Review/docs/prefill/project-cycle2/evidence/t-edge-8192-01/verified.json) transferred all four late requests, reducing mean wait from 3.96 s to 373 ms. One took 603 ms, above the 500 ms per-request gate. It spent 472 ms after pickup. Mean completion grew 5.23%. All 36 turns were correct. Hold the change. The independent precommit screen stopped before its first loaded process. Its two direct controls appear only in the exclusion ledger.

## 8K chat before GPU submission

The [complete 8K screen](../Review/docs/prefill/project-cycle2/evidence/v-screen-8192-02/verified.json) won the four loaded pairs at callbacks 8 and 16. Mean scheduled wait fell from 212.69 to 177.30 ms. The mean last output took 14.293 s versus 14.253 s. All 32 turns were correct and all 560 IDs and 32 active states matched.

Keep the change disabled. Loaded sampled memory rose by 7.36 MiB. Lifetime RSS and footprint also rose by about 8 MiB. The [preregistered rule](../Review/Research/ProjectPathCheck/VETO.md) allows no increase on any maximum. The first interrupted attempt is excluded. Four loaded pairs cannot establish p95.

## Single-use 32K chat transfer

The [revised screen](../Review/docs/prefill/project-cycle2/evidence/t-edge-32704-02/verified.json) passed its timing gate. All four late chats reached B and visible text appeared in 392–395 ms, versus 6.326 s on average when deferred. Mean last delivery moved from 57.535 to 57.155 s. The 12 processes matched 672 token IDs and 36 active states. Peak sampled memory was 11.11 GiB. Chats and B were correct. A repeated its previous G64 error, so the total remains 24/36.

Test cancellation at the boundary next. Keep the 8K timing miss and the original 32K interruption visible. This screen cannot establish p95 or authorize release. The [interactive report](../Review/docs/prefill/project-cycle2/index.html) also separates lifetime peaks at warm reset from their growth during the 8K precommit comparison. The original memory gate still fails.

## 32K transfer cancellation registration

The [optional regression](../Review/Research/ProjectTransferCancel/README.md) uses the same detached producer and single-use inbox that passed the late-arrival screen. It deliberately synchronizes the gap after A. The [independent replay](../Review/Research/ProjectTransferCancelCheck/README.md) requires the original receipt and no direct retry. The three cases cover ordinary transfer, cancellation before B starts and cancellation after the fourth chat delivery. Both agents must match their own controls, and the cancelled private slot must stay absent.

Offline tests check the source and the recorded decision rules on synthetic mutations. Device execution remains pending. The timing screen, model quality and physical erasure are separate questions.

## Correct work at fixed KV capacity

The [sealed service replay](../Review/Research/ProjectCorrectThroughput/README.md) counts exact answers with an observed stop and charges failed work. With both sharing and chat priority, the single 8K queue delivered 12.19 correct jobs per minute versus 8.63 serially. The 32K rates were 2.10 versus 1.06. All four 32K configurations missed A. Zero 32K queues finished entirely correctly. Keep sustained capacity and tail latency open.

A [research admission helper](../Review/Research/ProjectMemoryEnvelope/README.md) replicated eight sets of KV charges and both deferrals. The total memory check needs measured, disjoint charges for resident work and scratch. It cannot treat a sample peak as a reservation.

## Do we know the scratch allowance?

The [C and C++ observation bridge](../Review/Research/ProjectAdmissionMetrics/README.md) checks trusted identities, charge disjointness, freshness, both quotas and the unchanged reader decision. On two sealed warm screens the active allocator grew by the same 247.5 MiB despite very different retained prefix lengths. One of twelve 8K chats and six of twelve 32K chats ended without an in-call process sample. Both packages correctly report missing workspace bounds. Keep the adapter advisory. The next test must collect observations at the admission and nested return boundaries.

## Cancellation at the handoff

The original transfer build stopped at compile time. Swift rejected a fileprivate extension of a private class. No request was registered against that build. The [revised source](../Review/Research/ProjectTransferCancel/README.md) inherits the class access scope and binds the corrected source digest in the [checker](../Review/Research/ProjectTransferCancelCheck/README.md).

The M5 Pro build completed. The shared device queue still has to check the original response, cancellation before admission and cancellation after four visible chat IDs. Preserve both readers’ state, private isolation and the original score before considering any integration.

## Measure the memory used while a reader pauses

The [observation-only reader](../Review/Research/ProjectAdmissionProbe/README.md) brackets the existing admission, return and resume boundaries. Compare a warmed chat alone, during prompt processing and after the eighth callback. Reconcile paused work, private tails and the foreground reserve. Keep cumulative MLX peaks, process samples, lifetime footprint and mapped extents separate.

The M5 build and synthetic checks passed. The eight-thousand-token panel must finish with matching controls, intended routes and private deltas before any longer panel. The harness cannot authorize adaptive execution. A missed observation or unexpected delta holds the next stage.

## Registration on a shared checkpoint

The initial observation stopped before plan creation. The file test rejected this model’s two relative links to weights in its aligned sibling. The corrected [registration](../Review/Research/ProjectAdmissionProbe/README.md) binds this exact pair or plain regular files, compares entry and target identities, and retains the ten-file digest check. No weights changed. The new attempt uses its own directory.

The [accounting check](../Review/Research/ProjectMemoryObservations/README.md) evaluates each reservation against an inclusive byte ceiling. The synthetic panels require the largest KV reservation at B. Even if the known charges fit, unverified scratch and host costs still block automatic admission. Device observations are pending.

## Size the reservation to the authenticated prefix

The [experimental restore overlay](../Review/Research/ProjectRestoreFit/README.md) reads the digest records on the open project archive and limits the reservation to matching chunks. The ordinary sequential checks and ownership requirements remain in force. Seventy-nine fixture checks cover cancellation, corruption and byte-for-byte restoration. This code is confined to an opt-in research build.

The [registered pilot](../Review/Research/ProjectRestoreFitCheck/README.md) compares the stock and fitted routes on synthetic midpoint edits and unchanged projects. The predicted 90 MiB and 630 MiB reductions apply to reserved KV at 8K and 32K. The staged pilot must verify the actual allocation, every prediction and active digest, and report the sampled process peak separately. A concurrent 2.5 GiB admission check requires its own test.

## Late chat, correct replies and cache admission

The [32K precommit screen](../Review/docs/prefill/project-cycle2/evidence/v-screen-32704-01/verified.json) saved 46.03 ms on average over four loaded arrivals. All 504 predictions and 32 active states matched. The 16 chats were correct, while A missed all eight requests. Two idle and three busy memory maxima rose. Keep the change off despite four timing wins and a 10.898 GiB maximum process sample.

The [prior depth screens](../Review/Research/ProjectWarmCompletion/README.md) now include stop delivery and correct work per minute with failures visible. The [planner test](../Review/Research/ProjectRestoreAdmission/README.md) verifies near-limit decisions for eight synthetic cases, including deferral of the original 32K midpoint reservation and a later replacement. Loaded admission at that budget remains unproven.

## Admission after a midpoint edit

The [service test](../Review/Research/ProjectRestoreService/README.md) binds both fitted restore controls and requires the smaller service run before the 32K case. Under the 2,560 MiB KV ceiling the predicted charge for the second agent changes from 3,060 to 2,430 MiB. Replacing the first agent would require 3,172.5 MiB and must still defer without mutation.

These are ledger predictions and CPU contract checks. Each served output and active cache must match its own fresh control. The synthetic foreground fragment stresses allocation and interruption only. No live memory saving, chat accuracy or deployment decision follows from the protocol.

## Interruption during the 32K handoff

Three M5 Pro synthetic requests tested the normal handoff, cancellation before admission and cancellation after four chat callbacks. Require the two agents to match their isolated IDs and active states. A normal chat must commit once and interrupted chats must never commit. The [replay](../Review/docs/prefill/project-cycle2/evidence/transfer-32704-01/verified.json) matched all 147 agent IDs and seven committed states. Seven chat IDs committed on the successful path. Neither cancellation committed a chat. Sampled peak was 11.095 GiB with no observed swap growth. Agent A repeated its original retrieval error on all three requests. Agent B remained correct. This closes the safety check only. Sustained responsiveness and retrieval quality remain separate gates.

## Chat interruption and retained cache charges

The [8K paired run](../Review/docs/prefill/project-cycle2/evidence/y-screen-8192-01/verified.json) tested a checkpoint every ten layers instead of once per prediction. Sixteen processes matched 560 delivered IDs and 32 active states with 32 correct replies and sampled memory below 9.51 GiB. Scheduled mean chat wait under load improved from 211.03 to 187.98 ms. Only two pairs met every required timing condition, both at the earlier signal. Keep the ordinary policy. Three wins covering both signal times were required. The four pairs cannot establish a tail percentile.

The [CPU guard](../Review/Research/ProjectWidthAdmission/README.md) exercised 44 simulated admissions. At a 1,800 MiB cache cap, correcting the reserve alone still undercounts a K32 receiver. The actual requirement is 1,805 MiB. Keep the old state charged and defer admission. Temporary device memory remains unknown. The [binding lifetime checks](../Review/Research/ProjectChatHandoff/README.md) use a fake backend. Neither change grants live dispatch or claims a device gain.

## Keep separate private evaluations

In the [8K screen](../Review/docs/prefill/project-cycle2/evidence/s-screen-8192-01/verified.json), scheduled mean wait under load was 193.45 ms for the original and 193.67 ms for a single evaluation. The service difference between busy and idle rose 0.61 ms against a required reduction of 20 ms. Three idle memory maxima increased. The 16 processes delivered 560 IDs and matched all 32 answers and states, with 9.44 GiB peak sampled and zero swap-outs. Four blocks per arm cannot estimate p95.

The [late interruption overlay](../Review/Research/ProjectInterruptionBudget/README.md) tests the last two layer boundaries. The [live K32 inventory](../Review/Research/ProjectWidthInventory/README.md) checks eleven admissions and thirty resource snapshots only after successful shared-service verification. Those two procedures passed offline checks. Neither is enabled in the product.

## Preserving state across edits and interruptions

On the M5 Pro, an [8K midpoint edit](../Review/docs/prefill/project-cycle2/evidence/fit-8192-01/verified.json) left 4,096 reusable tokens. Sizing the restore to the verified boundary reduced the reservation from 472.5 to 382.5 MiB. The unchanged case saved zero. Across six requests, 384 generated IDs and six final cache states matched. The edited pair reached visible output in 7.909 and 7.912 seconds. This measures a 90 MiB reservation change. A resident-memory or speed gain needs separate evidence.

Both [prompt interruption](../Review/docs/prefill/project-cycle2/evidence/retain-layer-8192-01/verified.json) and [decode interruption](../Review/docs/prefill/project-cycle2/evidence/retain-decode-8192-01/verified.json) preserved the earlier chat and both agents. Each verified 183 IDs and 15 slot checks. They establish functional behavior on the fixed inputs. Sustained tail latency and the longer restore remain open.

The [four-window harness](../Review/Research/ProjectSustainedChat/README.md) exposed two missing Swift helpers on its first build. Regression tests now use the exact staged build flags and reproduce the failure before checking the corrected guards. No route changes by default.

## K32 shared histories on one 32K project

The [14-process replay](../Review/docs/prefill/project-cycle2/evidence/sharedk32-32704-01/verified.json) matched all 762 loaded predictions and 24 active caches against K32 controls. On these repeated questions, A recovered from 0/22 natural completions through stop in earlier G64 records to 7/7 with K32. B and chat each scored 7/7. Keep nine forced turns separate. One four-ID cancellation, two deferrals and three correct retries remain visible. Peak sampled memory was 11.44 GiB without swap-outs. A never received B’s prefix in this test. Check both directions and request order before recommending a route.

The [host admission review](../Review/Research/ProjectColdAdmission/README.md) covers 401 samples from 16 earlier fresh requests. A 12 GiB total example with 1 GiB of other obligations and 112.5 MiB for chat left the current 32K path 61.4 MiB short. The launch and one-shot reservation checks have no dispatch authority. No fresh-reader latency credit here.

## Separate waits on the 32K private path

The [16-process comparison](../Review/docs/prefill/project-cycle2/evidence/s-screen-32704-01/verified.json) reduced mean busy wait from 260.08 to 259.96 ms. All 16 private chats were correct and 32 states matched, but A missed its question eight times. Both idle and loaded sampled, RSS and footprint peaks rose. Keep separate waits. Hold the [priority study](../Review/Research/ProjectChatPriority/README.md) at the source stage. Next checks are earlier pickup and verifying every last projection word before private delivery. These screens have no p95 credit.

## Smaller one-shot reservations at both lengths

The [eight runs](../Review/docs/prefill/project-cycle2/evidence/tight-01/verified.json) saved 45 MiB of reserved cache per single request. Sampled peaks fell in four pairs by 37.22 to 74.70 MiB. All 256 paired predictions and the four active histories matched. The first 8K lifetime RSS peak rose 3.06 MiB. Both arms kept the same 15/16 and 4/16 field totals. These are known inputs with one pair per document. No first-token claim.

The [fallback check](../Review/Research/ProjectReservationTransition/README.md) covers the full allocation including protected chat. A 32K one-shot result with a 512-ID follow-up could need 3,060 MiB to preserve the original cache during a copy. Use stock for likely continuations. Keep smaller reservations in research.

## Retain or replace the private chat safely

In the [8K replacement cancellation](../Review/docs/prefill/project-cycle2/evidence/retain-cancel-chat-8192-01/verified.json) the original chat survived while both agents completed. When [A cancelled](../Review/docs/prefill/project-cycle2/evidence/retain-cancel-agent-8192-01/verified.json), the new chat committed and only its 22.5 MiB remained. The runs matched 315 IDs and 30 slot checks combined. Neither run measures sustained p95.

The [CPU turnover test](../Review/Research/ProjectLayerTurnover/README.md) verified 80 layer transitions using scaled payloads. A lingering alias blocks growth. Aborting after the first release requires recomputation. A projected 1,656 MiB at 32K assumes proven device release. Keep full overlap charged until that condition is measured.

## Check the first visible digit and retain every attempt

The [8K memory trial](../Review/docs/prefill/project-cycle2/evidence/admission-8192-02/verified.json) delivered 133 matching IDs, seven matching active states and seven correct outcomes. The sampled peak was 9.50 GiB. Non-KV costs are unbounded. Keep admission in observation mode.

The [independent timing check](../Review/Research/ProjectVisibleCallback/README.md) confirmed the first visible digit in all 80 jobs in two earlier screens, including incorrect answers. An in-memory delay that still satisfied the old check is now rejected. Keep the original verdict available and suppress any latency claim if the stricter test fails. Only 100 paired arrivals per condition can establish p95.

## Test private chat during K32 generation

The [K32 warm screen](../Review/Research/ProjectWarmKeys/README.md) requires the completed reverse receiver and a separate cancellation, retry and revocation test. Recheck the same binary, held cache, private reset and active states before measuring service. Count missed service windows even when the model answered correctly.

The 16-process schedule repeats three requests after a private preload. It can check 40 service answers and 784 output IDs. Exclude all 112 preload IDs. The CPU tests exercised the collector format, independent scorer and missed-window display. A hardware result is still required. The 100-pair p95 and release decisions remain separate.

## Swift admission checks at the cache boundary

The [reader adapter](../Review/Research/ProjectLiveAdmission/README.md) checks the native cache plan before the request consumes its grant. During suspension, the child spends the existing foreground reserve. Detached storage stays charged until the owner acknowledges retirement. Missing authority leaves the experiment unavailable.

The CPU test ran 285 checks. Two Swift clients linked the same guard to separate G64 and K32 public planners. Their shared 32K workload required 1,710 and 1,805 MiB respectively. At 1,800 MiB only G64 fit. Both deferred at one byte below their own boundary. The full Swift reader type-checked with both layouts and both switch positions.

The test owner supplies simulated capacity. No model ran in this study. Device-level scratch guarantees and physical retirement are still open. Neither the live reader nor the fallback changed.

## Keep interruptions and answer quality separate

The [completion review](../Review/Research/ProjectWarmCompletion/README.md) now preserves counts and charged durations on a complete resource failure. A peak of 12 GiB or higher, or an unobserved memory poll, withholds the comparison's timing and rates. Both existing depth screens kept their original scores. A simulated 200-process panel confirmed that a single limit sample holds both arms, even if the loaded and idle observations otherwise match.

The report checks the first visible digit before invoking the completion review. The 100-pair panels separate missed interruptions, deferred retry, native resumption, individual task accuracy and groups in which all three replies were correct. The first-visible target requires both p95 ratios at or below 1.10 and zero missed service points. The synthetic panels provide no speed or quality evidence.

## Follow shared mappings through the final buffer release

The [optional prefix witness](../Review/Research/ProjectPrefixDrain/README.md) tracks a single allocation across MLX views, Metal no-copy buffers and its native owner. A clean release needs every matching callback, final token disposal and one successful virtual unmap. An incompatible key, a failed release or a second claim cannot supply credit.

In each of two CPU fixtures, 579 assertions passed per layout, including simulated late callbacks. Both full readers, across G64 and K32 with the feature on and off, passed [Swift and Objective-C++ source checks](../Review/Research/ProjectPrefixDrain/typecheck.json). These tests grant zero live bytes. The next check must use real device views and buffers. Private allocations, scratch and total physical memory remain separate.

## One owner, one delayed memory release

The [registry](../Review/Research/ProjectPrefixRegistry/README.md) passes 553 CPU checks across both layouts. Cancellation, an active create, a stale generation or a missing witness cannot unlock a second allocation. The 32K G64 example needs 3,150 MiB before confirmed retirement and 1,800 MiB afterward. K32 would need 3,325 MiB and 1,900 MiB respectively. These are budget calculations on a scaled fixture.

The [wrapper test](../Review/Research/ProjectPrefixDevice/README.md) compiles both MLX and Metal layouts and checks both release orders. Device execution is pending. Keep the full charge until the host and device evidence can be joined under the same identity. No running reader receives a reservation from this milestone.

## Keep cancelled history charged until the original owner can confirm release

The [native bridge](../Review/Research/ProjectPrefixBridge/README.md) binds a Swift reader to its actual registry watcher. Its scaled CPU fixture passed 1,090 assertions and released 15 test pages. Both settings typechecked for G64 and K32. The fixture substitutes the ledger and creation call. Physical release and live memory admission remain unverified.

In four 32K processes the [late memory study](../Review/Research/ProjectChunkDrain/README.md) located 218–219 MiB of additional peak dirty memory late in prefill. Compare nine and 161 waits to zero, in both orders. Require matching predictions and active state, at least 64 MiB saved on each question, no increase in sampled process peak and at most 3% first-token cost. Keep the ordinary reader and fallback enabled. No new timing result is claimed.

## Testing the same prefix through release and a late chat arrival

The [joint mapping test](../Review/Research/ProjectPrefixJoint/README.md) follows one unpublished allocation from validated registration to destruction, conditional on a successful two-layout device control. The [late interruption test](../Review/Research/ProjectLateWarm/README.md) requests private chat after the 23rd delivered ID, when the earlier warm screen may have missed that depth. It requires a real callback followed by a genuine resume. An early stop is recorded separately. These are test protocols. Neither changes the engine.

The [snapshot runner](../Review/scripts/project/review_snapshot.py) now runs the public offline checks in one command and lists omitted source-dependent checks. It cannot replace the hardware trials.

## Two agents on compatible and unrelated 32K histories

The [42-process screen](../Review/docs/prefill/project-cycle2/evidence/c-screen-32704-01/verified.json) covered four scenarios per project type on an M5 Pro. Mean time to the last output with sharing and chat priority fell 107.08 to 61.10 seconds for compatible projects using 30,660 authorized public IDs. For unrelated projects it rose 105.83 to 112.29 seconds. The [breakdown](../Review/docs/prefill/project-cycle2/evidence/c-screen-32704-01/summary.json) shows both the serial comparison and the independent completion limit for adding priority to sharing. One unrelated case exceeded that limit at 139.547 versus 118.419 seconds (+17.84%). Each setting ran once per scenario and the order varied by phase.

All 1,792 loaded predictions and 96 active states matched. Agent A repeated its solo miss in all 32 queues, giving 64 of 96 correct responses and zero fully correct queues. Peak sampling left only 5.67 MiB below 12 GiB. Hold matched arrivals and preserve the fallback. Repeat the failed comparison in both orders and test the second reader’s temporary memory separately.

## Releasing public history and accounting for private chat

Both libraries read all 92.5 MiB in the M5 Pro [512-row release probe](../Review/docs/prefill/project-cycle2/evidence/pd-01/verified.json). The test used G64 and K32 with both release orders. Each library ran 960 finalizers. The four mappings were each unmapped once. All four stale and four duplicate claims failed as required. This qualifies the experiment for a larger mapping check. It grants no shared capacity and measures no model speed.

In the three-process [32K chat check](../Review/docs/prefill/project-cycle2/evidence/admission-32704-01/verified.json), all 119 predictions and seven active states matched. Five answers were correct. Agent A missed both times, as it did alone. Observed peak usage reached 10.876 GiB during 16 samples without a missed poll or a swap-out. The [accounting replay](../Review/Research/ProjectMemoryObservations/README.md) gives a 10,100,981,760-byte floor for model and KV together. Scratch and other allocations still need independent bounds. The [private cancellation rehearsal](../Review/Research/ProjectCreatorRollback/README.md) preserves committed chat data and requires release acknowledgement before the next agent can enter. Keep automatic admission disabled.

## Edited context and chat under load

The [32K restore run](../Review/docs/prefill/project-cycle2/evidence/fit-32704-01/verified.json) saved 630 MiB of reserved cache on a midpoint edit and zero on unchanged context. All 384 predictions and six active caches matched. The [8K compound control](../Review/docs/prefill/project-cycle2/evidence/rs-8192-01/verified.json) completed ten processes with 2,112 forced IDs and zero agent quality failures. Chat quality was out of scope. These measurements confer no fresh-read or physical memory credit.

The [four-process repeat](../Review/docs/prefill/project-cycle2/evidence/unrelated-32704-01/verified.json) met the 10% completion guard in both orders (+0.20% and −2.02%). Chat priority reduced the wait for visible text from 102–108 s to 256–260 ms. All 224 predictions and 12 active states matched. Only 8/12 answers were correct and no queue got all three right. Preserve the [original failure](../Review/docs/prefill/project-cycle2/evidence/c-screen-32704-01/verified.json) and withhold the p95 claim. The [storage checks](../Review/Research/ProjectTensorCustody/README.md) keep the private memory charge until actual release is verified.

## Interruptions and a stopped 32K service test

The [32K decoder interruption](../Review/docs/prefill/project-cycle2/evidence/y-screen-32704-01/verified.json) reduced mean chat wait under load from 267.87 to 249.39 ms across four paired wins. All 504 delivered IDs and 32 states matched. All 16 chats succeeded. Agent A missed the answer in all eight loaded runs. Retain the fallback and [8K two-pair shortfall](../Review/docs/prefill/project-cycle2/evidence/y-screen-8192-01/verified.json). No p95 claim follows.

The [compound restore](../Review/docs/prefill/project-cycle2/evidence/rs-32704-01/verified.json) stopped 54.46 MiB over the 12 GiB process limit in the first loaded, unedited stock configuration. Six preceding controls verified 576 predictions including three wrong answers. The edited mapping never ran. Isolate the allocation peak before any further admission decision. Keep [private aliases charged](../Review/Research/ProjectPrivateDrain/README.md) and account for [loader input payload](../Review/Research/ProjectLoadBound/README.md) separately.

## Four interruptions on the same 8K reader

In the [8K sustained screen](../Review/docs/prefill/project-cycle2/evidence/sustained-8192-01/verified.json), all four chat callbacks met the matched 10% limit. The first callbacks arrived in 177.84–179.10 ms under load and 174.81–176.90 ms at idle. The two agents resumed after interruption. Recovery after a deliberate cancellation passed in a separate process. The loaded run completed eight correct tasks in 25.12 s, equivalent to 19.11 correct tasks per minute on this repeated work. Peak observed memory was 9.72 GiB. These four windows cannot establish p95 or performance on new documents.

The [100-pair checker](../Review/Research/ProjectWarmContinuity/README.md) keeps the arrival clocks, progress and observed memory together. The [restore checker](../Review/Research/ProjectRestoreCapCheck/README.md) distinguishes a 192 MiB reusable allocator cache limit from an overall memory guarantee. The earlier 32K memory failure stands. Both guarded comparisons need separate device results.

## Shared 32K histories and a smaller 8K reuse pool

[Five K32 services](../Review/docs/prefill/project-cycle2/evidence/inventory-32704-01/verified.json) tested whether both synthetic agents could keep their histories while servicing private chat. Across 11 admission decisions and 30 snapshots the shared path required up to 1,805 MiB of cache. Keeping both histories private would have needed 3,182.5 MiB against 2,560 MiB allowed. The second agent waited for the first to release its history and then ran. All 126 completed predictions and six active states matched their controls. Four cancelled IDs were excluded. The largest sampled process footprint was 10.84 GiB. Preserve charges for unobserved storage during a pause.

The [192 MiB allocator reuse limit](../Review/docs/prefill/project-cycle2/evidence/rc-8192-01/verified.json) reduced the largest sampled peak across ten 8K requests from 10.597 to 9.467 GiB in separate trials. The four loaded services saved 649 to 1,343 MiB. All 832 agent and save IDs and 1,280 private stress IDs reproduced. The private ticket tested memory pressure only. Keep the [earlier 32K overshoot](../Review/docs/prefill/project-cycle2/evidence/rs-32704-01/verified.json) visible. A separate 32K test must check timing, capacity and answer quality independently before any admission change.

## The next background callback accounts for most of the extra wait

In [100 matched G64 pairs](../Review/docs/prefill/project-cycle2/evidence/w-generation-32704-01/verified.json) at 32K on the M5 Pro, scheduled p95 from arrival to first chat text rose from 235.135 ms to 287.179 ms. The 1.10× ceiling was 258.649 ms. Both clocks and both orders failed. The [independent replay](../Review/Research/ProjectWarmQueueAudit/README.md) found that arrival preceded the next agent token by 44.466 ms on average, 89% of the loaded queue. Removing the later drain alone from each row would still leave scheduled p95 at 279.703 ms. Investigate an earlier poll before submission.

All 200 chats were correct. All 100 interrupted jobs resumed. A repeated a wrong answer 100 times and B was correct 100 times. The result was 2.05 correct jobs per service minute and 1.89 per process minute at the 2,560 MiB KV limit. Peak sampled memory reached 10.957 GiB. No launch recorded a swap-out. Between launches, two system-counter changes included a long gap within one pair. Keep all pairs. These repeats measure one workload.

In [separate 8K controls](../Review/docs/prefill/project-cycle2/evidence/distinct-8192-01/verified.json), different private chats of equal length matched 467 predictions, including two cancelled prefixes. Sampling missed much of the first short control. Keep MLX peaks separate. The [CPU fixture](../Review/Research/ProjectRetiringHistories/README.md) checks the original and guarded admission paths. Its return receipts are synthetic. Existing hosts cannot reclaim credit from that evidence. The [restore hypothesis](../Review/Research/ProjectRestoreOverlap/README.md) requires an unchanged 32K peak during the targeted receiver interval before a hardware trial. No live policies changed.

## A fitted 32K restore admitted both agents after editing

[Ten processes](../Review/docs/prefill/project-cycle2/evidence/rc-32704-01/verified.json) completed, including four loaded services requesting a 192 MiB reuse setting. A fitted edited mapping charged 720 MiB for the public allocation in place of 1,350 MiB. With A, the live chat and the next chat reserve accounted for, B needed 2,430 MiB against the 2,560 MiB KV budget. The other layout needed 3,060 MiB and deferred B. Replacing A would have required 3,172.5 MiB. It was refused. All served answers and active caches matched their fresh controls. Three of the four agent controls were wrong. No quality or latency credit for the synthetic ticket.

[Peak sampled process memory](../Review/Research/ProjectRestorePeak/README.md) was 11.054 GiB. Neither unchanged process peaked during B. Do not advance the proposed unchanged receiver intervention. Preserve the original uncapped failure. A single run does not establish a causal saving from the reuse setting.

The [separate receiver control](../Review/docs/prefill/project-cycle2/OPERATIONS.md) hit 12,892,867,056 bytes during B's private chunk. One of 78 samples was 7.596 MiB over the ceiling. The original rejection replays with fresh samples, no missed polls and no in-process swaps. Neither cache-clearing attempt started. The [generation interruption screen](../Review/Research/ProjectGenerationInterrupt/README.md) now has an isolated before-submission check. Its CPU control supplies no timing or cancellation qualification.

## The 8K interruption test missed two criteria

The [16-process comparison](../Review/docs/prefill/project-cycle2/evidence/post-screen-8192-01/verified.json) preserved 560 predictions, all 32 answers and 32 active state digests. Three of four pairs favored checking for chat after layers 20 and 40. Mean scheduled wait fell from 197.31 to 189.97 ms under load, short of the 10 ms requirement. The standalone lifetime RSS maximum increased 6.59%, above the 2% guard. Do not escalate this change to 32K or claim a chat percentile.

Keep the new [two isolated memory probes](../Review/Research/ProjectRestoreChunkProbe/README.md) separate. The [resource veto](../Review/Research/ProjectForegroundReserve/README.md) checks the original capped controls before reservation and pickup. Matching that observed allocator floor grants no dispatch. Applying the [K32/V64 geometry](../Review/Research/ProjectRestorePitch/README.md) to the edited case projects 2,565 MiB for two agents, a maximum chat and a renewed reserve. Defer at 2,560 MiB. A different physical pitch still needs independent checks for compatibility, quality and actual residency.

## Two writers need independent inputs

Adjacent slots in the existing three-slot ring would let A overwrite B's next input. The [one-step replay](../Review/Research/ProjectBatchAdmission/README.md) requires separate control allocations and a sealed read-only prefix. Keep the serial path. The [edited chat estimate](../Review/Research/ProjectRestoreChatPitch/README.md) reaches 2,561.25 MiB with future stock cache slack, above the 2,560 MiB limit even with exact held allocations. Neither path can serve live traffic.

The [first](../Review/docs/prefill/project-cycle2/evidence/rch-32704-01/verified.json) and [second](../Review/docs/prefill/project-cycle2/evidence/rch-32704-02/verified.json) edited peak checks stopped because the device was busy. Neither supplied a memory or answer sample. Both interruptions stay visible.

## Verify the writer before assigning another prediction

The [launch-footprint comparison](../Review/docs/prefill/project-cycle2/evidence/footprint-01/verified.json) reproduced 256 IDs and both active-state comparisons at 8K. Both logbook answers still missed one field. Peak sampled memory reached 9.523 GiB. The busy guard stopped the first 32K attempt without a sample.

The first [two-writer build](../Review/Research/ProjectPairedPilot/README.md) linked a different library set. Use the reviewed 20-object inventory and test the first unequal feedback tokens under both encoder orders. The [admission model](../Review/Research/ProjectOverlapAdmission/README.md) puts another K32 pair at 2,567.5 MiB under the modeled page allowance. Hold until native custody and memory coverage are established.

The first offline replay stopped because the review lacked 13 required source files. Restoring the pinned kernel inventory, header, projection and Swift interface under `Review` allowed all 53 targeted tests to run. No engine source was substituted at runtime.

## Fresh 32K controls and foreground scheduling

The [second attempt](../Review/docs/prefill/project-cycle2/evidence/rk-32704-02/verified.json) scored 12/12 positions across three first-stop answers versus 4/12 for the corresponding G64 records. Edited B and the chat control remain unobserved. The [first attempt](../Review/docs/prefill/project-cycle2/evidence/rk-32704-01/verified.json) stopped before launching. Both interruptions remain visible. No restoration or service claim follows.

Across [100 matched 32K pairs](../Research/ChatTailControl/README.md), chat p95 exceeded the scheduled and actual thresholds by 28.530 and 28.520 ms respectively. Agent A missed the answer on every loaded run. Notification reached the controller one prediction late. Nine CPU checks cover an optional short wait at the callback. Keep the default unchanged. The [private writer test](../Review/Research/ProjectWriterTrial/README.md) needs a complete parent and a new controlled run. Its 23 offline checks cover the generator and the supervisor.

Preserve the registered queue, receipts and both Release inputs. Switch only after evidence replay and a locked device check of fresh output and fallback.

## Both agents can receive a shared 32K project

All five [natural-stop processes](../Review/docs/prefill/project-cycle2/evidence/receiver-32704-01/verified.json) passed, including 126 loaded predictions and six matching active caches. Each recipient processed 2,044 private tokens after reusing 30,660. Both 160-token chats read their entire prompt. Both cancellations retained only the intended producer and private chat. Peak sampled memory stayed below 10.850 GiB with zero swap-outs. The two loaded processes do not measure p95 or fresh-document speed.

Keep the next cancellation check separate and require the frozen combined source inventory. The [archive-miss verifier](../Research/ProjectFallbackAudit/README.md) and [supervised collector](../Research/ProjectFallbackCollect/README.md) passed 20 offline checks. During migration, verify the live build separately from the original combined study. The empty-archive pilot must preserve all predictions and active state, restore zero history and recompute the complete prompt. It tests one fallback route only.

The [receiver input checks](../Research/ReceiverInputs/README.md) passed 15 tests. Offline parent replay with the registered tokenizer and in-memory generation reproduced all 29 Late Receiver, 34 Shared Packed and 41 Warm Keys source files. The 16-process Warm Keys screen still requires a separately verified cancellation control with the same binary.

## A cancelled prefix survived until both sets of readers finished

Can we revoke an unpublished shared prefix while a second reader still holds it? The [four synthetic trials](../Review/docs/prefill/project-cycle2/evidence/pj-01/verified.json) exercised the full 30,660-row prefix in a 32,704-row allocation, with G64 and K32 layouts and both release orders. The surviving API read every expected byte. All 960 MLX and 960 Metal finalizers ran, each mapping was unmapped once and the registry had no unclaimed witnesses. All stale and duplicate cursor attempts were refused. Each pending charge remained in place until a separate synthetic acknowledgment.

Keep this path experimental. No model or chat ran. The memory counters cover different resources. Neither an inference memory saving nor a scheduling improvement follows from this test. The [handoff timing checks](../Research/HandoffTiming/README.md) passed 12 offline tests. The next step is to measure chat service and background progress under actual load with an idle control.

The [private lookahead check](../Research/PrivateLookahead/README.md) addresses an independent blind spot. The decoder can drain one additional row after the seventh prediction. A changed byte there leaves the logical digest unchanged. Eight CPU tests verify a separate check for that row, the active region and untouched padding. The synthetic result cannot establish that a live buffer was released safely.

## The sustained 32K comparison stopped during its second process

Can chat cancel one of eight requests and preserve accurate progress under load? The [first arm](../Review/docs/prefill/project-cycle2/excluded/sustained-long-32704-01/plan.json) cancelled one request and committed seven. Three of three completed chats were right. Two of four background answers were wrong. The replay retained both misses and all 123 expected callbacks.

The collector stopped on a change to the system swap counter in process two. Only its start marker exists. The count, source and exact exposure cannot be reconstructed. The third process did not run. Keep this [exclusion](../Review/docs/prefill/project-cycle2/exclusions.json) out of the speed and memory scorecards. Require a new complete three-arm registration before evaluating a 95th percentile or admitting the dependent sustained K32 test.

## More frequent checks shortened chat waits and delayed background work

Could four chances to interrupt each first-chunk layer improve chat without delaying both agents? At [eight 8K arrival times](../Review/docs/prefill/project-cycle2/evidence/p-poll-8192-01/verified.json), mean scheduled wait fell from 201.47 to 190.49 ms. The new policy won six pairs and four wins came from new pickup points. All 1,008 predictions, 48 active states and 48 answers matched.

The second agent needed 4.22% longer to its first prediction. Overall completion increased 4.80%, from 14.535 to 15.234 seconds. Both exceeded the 3% limit. The peak lifetime physical footprint also rose 93.52 MiB. Keep the existing schedule. Eight deadlines cannot establish p95. Test a cheaper way to observe the inbox before increasing polling frequency.

## Fewer projected rows did not improve loaded private service

The [8K private chat comparison](../Review/docs/prefill/project-cycle2/evidence/priv-head-8192-01/verified.json) ran all 128 prompt rows through the model. Passing the last 32 rows to the vocabulary head reduced nominal logits storage by 27.82 MiB. All 16 final vectors, 560 delivered IDs, 32 active states and 32 answers matched.

Loaded pickup to visible text took 196.30 ms with the existing head and 200.59 ms with the shorter one. Two of four pairs improved after pickup. Only one improved on both the submission and pickup clocks. The largest loaded sample increased 3.17 MiB and idle lifetime footprint rose by 16,456 bytes. One pair contributed 219.87 ms of the 235.41 ms total idle saving. Keep the full head. The separate 160-ID prompt needs its own measurement. Four pairs cannot establish p95.

## Splitting only the last chunk would miss the earlier peak

The [edited 32K comparison](../Review/docs/prefill/project-cycle2/evidence/rch-32704-03/verified.json) completed a save and all four loaded services in stock, marked, marked, stock order. All 1,600 predictions, active cache comparisons, branch snapshots and admission results agreed with the original controls. Three of the four fresh agent answers were wrong. The private chat has no quality score.

Using one-based chunk numbers, the MLX allocator first reached its maximum in chunk 6 of 8 on both marked runs. The process samples peaked in chunk 7 on the first and 8 on the second. All tied observations were inside those intervals. The largest process sample across all five launches was 11.1631 GiB. The loaded MLX peak was 10.7901 GiB throughout.

Keep the unsplit path. A final-only split cannot address the observed first allocator peak. Inspect the lifetimes of allocations starting by chunk 3 and keep the separate unchanged-project chat comparison independent. This restored workload provides no fresh first-token or quality gain.

For a 64 MiB reduction on both marked runs, examine B from chunk 3 onward. In the [second marked run](../Review/docs/prefill/project-cycle2/evidence/rch-32704-03/verified.json) a sample fully inside chunk 3 reached 11,302.86 MiB, just 24.20 MiB below the process maximum. Leaving that earlier sample unchanged would prevent a 64 MiB reduction even if all later work became free. On both runs the recorded MLX maximum before chunk 5 was only 40.44 MiB below the final peak. These differences bound changes that preserve earlier samples. They do not forecast savings on another launch.

## A smaller output projection lowered the restored chat peak

The [32K restored project](../Review/docs/prefill/project-cycle2/evidence/rti-32704-01/verified.json) received the same private 2,048-token chat. Its final scores used only the last 64 rows in the candidate. Both paths kept the original 2,048 input rows. Across a synthetic save, the original loaded control and four comparisons, all 1,984 forced predictions, active caches, branch snapshots and admission results matched their controls. The four instrumented launches agreed on the digest of all 151,936 final BF16 vocabulary scores.

| Order | MLX peak saving | Sampled process saving | First chat ID | End of chat | Whole process |
|---|---:|---:|---:|---:|---:|
| Full then 64 | 143.87 MiB | 209.39 MiB | 94.43 ms earlier | 83.00 ms later | 526.10 ms later |
| 64 then full | 143.87 MiB | 26.02 MiB | 109.61 ms earlier | 22.41 ms earlier | 19.16 ms later |

Each order ran once. The smaller projection saved memory and returned the first token sooner, but both whole processes ran longer. The service included agent work and verification. The chat was unscored and three original agent failures remain. Require repeated end-to-end comparisons and an independent answer-quality check. Keep the current reader and fallback enabled. This workload cannot qualify the fresh first-token goal.

## Generation at 8K left chat waiting too long

The [100 matched pairs](../Review/docs/prefill/project-cycle2/evidence/w-generation-8192-01/verified.json) alternate which condition starts first. Each loaded process served a chat and two background requests. Every loaded answer stopped correctly, and the agent resumed in all 100 cases. The workload repeated known requests. It establishes scheduling behavior on those tasks only.

| Time to first visible text | Idle p95 | Loaded p95 | Limit | Ratio |
| --- | ---: | ---: | ---: | ---: |
| From scheduled arrival | 181.815 ms | 217.016 ms | 199.996 ms | 1.194× |
| From submission | 181.815 ms | 217.004 ms | 199.996 ms | 1.194× |

The 1.10× threshold failed for both clocks, including every leave-ten-out block. Only one matched pair met both individual 10% limits while completing all three jobs correctly and continuing background work. This last count is a separate diagnostic.

* The loaded workload completed 12.34 correct tasks per minute of service or 9.58 per minute of process time. The latter includes startup. The slowest background completion took 20.74 s.
* All 400 active-state comparisons matched. Peak sampled use was 9.509 GiB without swap-outs or missed polls. Sixty-one short turns completed between samples.
* Median scheduled wait increased by about 36 ms per matched pair. Removing queue time arithmetically while freezing the other intervals leaves two loaded observations above the idle threshold. This is a scheduling hypothesis and has no timing credit.

Keep the normal reader and fallback. The independent 32K experiment still has an agent answer failure. Measure both arrival clocks, the same memory guards and the background completions on any new candidate.

## A warm foreground chat can be correct while both service goals fail

**One wrong background answer repeated at 32K.** [One hundred matched pairs](../Review/docs/prefill/project-cycle2/evidence/w-prompt-32704-01/verified.json) compared idle chat with chat arriving while an agent read a document. Chat and agent B were always correct. Agent A missed the same answer 100 times. All three prompts, prediction streams and cache digests were identical across the loaded conditions here and [during generation](../Review/docs/prefill/project-cycle2/evidence/w-generation-32704-01/verified.json). This is one repeated workload. The scheduled p95 rose from 235.88 to 294.66 ms against a 259.46 ms limit. The p95 from submission reached 284.65 ms. Neither clock passed.

| 32K prompt arrival | Idle | Loaded |
| --- | ---: | ---: |
| First visible text p95 from scheduled arrival | 235.88 ms | 294.66 ms |
| First visible text p95 from submission | 235.88 ms | 284.65 ms |
| Time to correct chat completion p95 from scheduled arrival | 423.50 ms | 560.27 ms |
| Correct stopped answers across all roles | 100/100 | 200/300 |

Background work continued after every chat. All 400 active-state checks matched. No loaded run completed all three answers correctly. Thirty-two pairs met both individual clock limits. Neither aggregate limit held under either run order or after omitting any consecutive registered block of ten.

Every error stays in the denominator. Loaded work delivered 2.04 correct completions per service minute and 1.88 per process minute. The longest background completion took 78.26 s. Sampled peak was 10.562 GiB with zero missed polls or swap-outs. Eight short turns fell between memory samples. This cannot bound every allocation.

First verify the separate K32 cancellation control and the warm screen. A passing screen would still need independent tail validation. No service, policy or release change.

## Checking chat while encoding another token

**An earlier chat check saved 45.36 ms on average during generation.** The [32K interruption screen](../Review/docs/prefill/project-cycle2/evidence/interrupt-32704-01/verified.json) paired four loaded runs per path and kept eight idle controls. Checking for private chat after layer 8 and again before submission let the reader discard four unfinished commands before the GPU received them. All four loaded comparisons improved. The mean signal-to-visible wait fell from 283.427 to 238.067 ms. Time from inbox receipt to detection fell from 44.495 to 0.061 ms. This screen cannot separate the effects of the two checks.

All 504 delivered IDs and 32 active states matched. All 16 chats and eight B answers were correct. A repeated the same incorrect answer eight times. Background work passed its progress and completion checks. Peak sample reached 10.889 GiB with no swap-outs or polling misses.

**Hold.** The original absolute peak rule caught increases in the busy processes. Pair 11 → 10 had 7.891 MiB more lifetime RSS and 7.859 MiB more footprint at warm reset. The gaps after the request were +7.938 and +7.812 MiB. The differences in growth were +0.047 and −0.047 MiB. This does not identify which allocation caused the gap. Keep the memory veto. Four pairs cannot establish p95. The experiment discards unsubmitted work and does not test cancellation of a submitted command.

## What happened when the document changed

**History isolation at 32K.** [Fourteen standalone controls and sixteen loaded groups](../Review/docs/prefill/project-cycle2/evidence/c-safety-32704-01/verified.json) gave 2,391 matching predictions and 48 matching final active states. Each of six eligible groups reused 30,660 authorized rows. Different projects, changed width, prefix edits and private chat reused zero. Two cancellations after four predictions left the histories intact. Each retry repeated all four predictions, removed the grant once and rejected three subsequent calls. Ten groups deferred admission. Peak sampled usage was 11.100 GiB, with no missed polls or swapouts.

Only 30 of 48 loaded answers were exact. Chat passed 16/16, agent B 14/16 and agent A 0/16. The edit failed in isolation and under load. Its first number was five digits long. The original six-digit parser reported 0/4 fields. Keeping the four positions intact shows 3/4 correct, including the final field. That diagnostic gives no additional credit. These are repeated controls, including forced continuation, with no p95 or speed claim.

## Correct answers and one completion regression at 8K

**Fast chat at 8K still missed a completion limit.** A [fresh 42-process screen](../Review/docs/prefill/project-cycle2/evidence/c-screen-8192-02/verified.json) started from its own first control. All 96 answers across the 32 loaded groups were correct. The 2,016 delivered predictions and 96 active states matched their isolated controls. In four scenarios with compatible histories, average wait for visible chat fell from 17.510 s in serial service to 0.737 s with sharing and priority. Mean time until the last output fell from 23.896 s to 16.256 s. Peak sampled usage was 11.021 GiB with no missed polls or swapouts.

One long chat arrived after prediction eight. With both features enabled, that group finished in 20.895 s versus 15.659 s with sharing alone, a 33.44% increase against a 10% limit. Keep the combined setting on hold. These are scheduled examples with repeated inputs. No tail percentile or first-read benefit follows.

**Two writers passed a single extra prediction.** The [ten-process pilot](../Review/docs/prefill/project-cycle2/evidence/duo-8192-02/verified.json) matched 440 control IDs and 452 tentative IDs in both orders. Just 12 of the tentative IDs extended the histories. A veto before submission delivered neither prediction, cancellation after submission delivered only B, and revocation after A was accepted delivered only A. All ten steps overlapped a memory sample. No completed-answer or speed claim follows.

## Loaded 8K chat needs more than a shorter queue

**All 300 loaded jobs at 8K finished correctly. Chat still waited too long.** The [prompt interruption study](../Review/docs/prefill/project-cycle2/evidence/w-prompt-8192-01/verified.json) completed 100 paired idle and loaded trials. All 400 active states matched. Background generation made progress after chat in all 100 trials. Only 17 loaded groups also met both of their own matched timing limits. Correct loaded jobs averaged 12.14 per service minute on repeated questions.

| Endpoint at p95 | Idle | Loaded from schedule | Limit |
| --- | ---: | ---: | ---: |
| First visible text | 183.50 ms | 235.10 ms | 201.85 ms |
| Stop delivery | 384.99 ms | 505.55 ms | Diagnostic only |

Actual submission to visible text took 225.45 ms at p95. Sampled usage reached 9.383 GiB with zero missed polls and zero in-process swapouts. Forty-seven short intervals fell between samples. The maximum sampled value cannot bound every transient.

Across the [four paired studies](../Review/docs/prefill/project-cycle2/index.html), no row met the 1.10× idle p95 requirement. Each 8K row got all 300 loaded jobs right. In both 32K rows agent A repeated a wrong answer 100 times. The new table holds measured service and sender cost fixed while shortening queue waits. At 8K during reading, even a zero queue leaves seven scheduled waits above the limit, two too many. This diagnostic cannot certify a scheduling change.
