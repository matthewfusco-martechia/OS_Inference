# Prepare the follow-up NAX32 state during the first native answer

**Source proposal only.** Keep the normal reader and the 424.070541 ms aligned miss. This separate 16K diagnostic grants no physical run, speedup, release decision or credit toward either zero-reuse first-read target. It tests a declared two-turn service. A general chat host would also have to measure wasted preparation on conversations that end after one turn.

## Why one kernel

[compile-02](../../docs/prefill/project-cycle2/evidence/compile-02/index.json) observed the following host intervals. The two diagnostics ran in separate processes with uninstrumented stock between them at 168.595292 ms to follow-up text.

| Milliseconds | First | Last |
|---|---:|---:|
| Follow-up to first visible text | 439.109 | 174.406 |
| NAX32 direct creation before earliest MLX submission | 169.264 | 0.304 |
| First visible parent text through native return | 295.106 | 286.084 |
| First visible parent text through follow-up start | 295.242 | 286.195 |

The 168.961 ms difference for this one key exceeds the historical gap of 124.070542 ms. Split-K and its accumulator together account for a smaller 94.821 ms difference. A counterfactual removing 169.264 ms from the first diagnostic leaves 269.845 ms. No trial established that those calls can be hidden or that they caused the miss. Earlier launches can warm system-wide caches. The [host-only bound](../ProjectFollowUpSubmission/README.md) keeps 10 and 19 incomplete command clocks and no GPU overlap estimate. The [startup priming gate](../ProjectPipelinePriming/README.md) stays closed.

Here the original 16,384 rows and first visible callback come **before** preparation. There is no startup prebuild, new question, speculative inference, synthetic array or cache manipulation. The measured 26 new rows after 16,388 retained IDs are the only later inference. Control and candidate retain the ordinary two-command native window on both turns.

## Offline checks

From project-cycle2 use Python 3.11+ and only the standard library.

~~~sh
D=Research/ProjectFirstTurnReady
python3 -I -B -S "$D/test_ready.py" -v
python3 -I -B -S "$D/stage.py"
# Optional on a machine with the pinned public native and Cmlx sources
python3 -I -B -S "$D/test_ready.py" --source -v
python3 -I -B -S "$D/stage.py" --source
~~~

The two stage reports hash to `455156529b7fb82eb2661bcbd8a5aa41a5d827df0b96e3ba8e6bb6beaef29d39` and `b06ce9bf11309f73a41b55f6176009eda0877ee45100c7b99a590cc0227334b0`. [stage.py](stage.py) verifies the published submission report by replay, including its original verifier. [review.py](review.py) binds this source generator and the [TurnCommitTrial](../ProjectTurnCommitTrial/README.md) answer, state and process checks. The tests simulate an overlap by moving a copy of four archived call spans. They never observe new hardware. The negative cases exercise uncharged waits, no-op preparation, malformed or absent events, process and state changes, order, memory and power.

The optional dry render uses the public native a21dc7f source at `../project-interactive-check` and the parent's MLX Swift 7ede4fd6 dependency source only. It reproduces both unmodified source maps first. The new map contains 17 Swift/native/header files plus 1,667 package files. Its sorted hash inventory, prefixing the latter with `package/`, must give **2a0d0c8de3933e4b10935cc4d5363859e5ded5efb55fc68a985f03a7794d8542**. No model, live captures or generated binaries are read. Native compilation and execution remain unverified.

## Lifetime and instrumentation

* The pinned Swift host still enforces the original CLI and prepared ID digest. Require OS_FIRST_READY=0 or 1 explicitly. OS_FOLLOW_PHASE=1, OS_TURN_WINDOW=0 and OS_TURN_PARENT_CHECK=0 stay fixed. OS_TURN_AUDIT selects only the designated post-series direct audits. OS_FOLLOW_PRIME must be absent. Keep the original model, fixture, AC, lock and host checks.
* The CLI records first non-whitespace text in the original onText closure, then offers one job inside that same callback. PromptReader has already evaluated the prediction and cache, and Engine.cpp emits the first ID before starting native decode. Only the candidate submits a CPU work item. [Builder.inc](Builder.inc) calls the transposed affine4 BF16 helper of quantized.cpp lines 39–52 and 852–904 with group 64, BM32, BN64, BK64, WM2, WN2, aligned N, unbatched, no global scale. It requests no encoder or stream. The worker owns its autorelease pool and touches no Swift, tensor, KV, tokenizer or session object.
* The matching jit_kernels.cpp lines 1288–1305 call the normal library and pipeline lookup. Device.cpp lines 826–943 use a process singleton with shared reads and exclusive, double-checked writes. Cache erasure can mutate the kernel map under only the library mutex. The disposable copy aborts before *any* erase on both arms. [Ready.h](Ready.h) rejects foreign MLX lookups or a commit while isolated. The worker takes one extra retain on the PSO. The follow-up must hit that identical pointer 81 times through the ordinary cache lookup. The control must have one miss and 80 cache hits. Neither pointers nor source strings enter the report.
* The second turn starts its original clock **before** the worker join, template and graph. The group completion synchronizes the worker stamps. Shared diagnostics and pointer handoff use atomics. The offer-to-completion budget is 2 seconds with only the residual wait allowed at join. An overdue uninterruptible compiler call terminates the child. There is no safe mid-driver cancellation. Swift checks cancellation before entering each turn, after the join and before output. Its deferred close marks abort, drains within the remaining allowance and releases the PSO. An invalid offer, unavailable queue, wait expiry or erase is terminal (76–79). Other errors, missed callbacks and launch failures are terminal too. Preserve the failure and any completed prefix. No touched session is reused as a fallback.
* No power, cache, prompt, API limit or scheduler authority derives from these hooks. The worker could still contend with native decoding or expose driver work outside the traced calls. Unsupported sessions stay on the untouched installed reader before any experimental work.

## Coordinator handoff and independent decision

A separately reviewed supervisor and independent plan and evidence pins are required. `stage.sources()` returns two byte maps and a manifest in memory. If independently authorized later, use a new disposable slot. Use the Release Cmlx package and local-only build recipe in [FollowUpCompile/stage.py](../ProjectFollowUpCompile/stage.py) on the returned package. Validate the link manifest and dependency-list attribution for both Metal device.cpp and quantized.cpp. Use [TurnCommitTrial/reader.py](../ProjectTurnCommitTrial/reader.py) for the native objects, module maps, symlinks and Swift host. Replace the existing Cmlx.o **once** with the new Cmlx file list and omit the old OscillaEngine.o as in that reader. Recheck the stage, aligned checkpoint, fixture, Release inventory and resulting binary, dependency and object hashes before registration and after collection. The two stock builders by themselves produce different binaries from this proposal.

Freeze `review.proposal()`, the collector hash and all identities in one fresh registration. Use the same executable for all six processes. Run stock, candidate, candidate, stock, then direct audits stock and candidate. The first physical call remains in the denominator. No sleep, cache eviction, priming child or dropped cold trial. Two consecutive CLI turns permit only the measured inter-call gap. Preserve the exclusive 48 GiB M5 Pro AC guards, no swap-outs, idle tests, original 120 s child and 1,200 s series deadlines, 750 ms polling, no misses and strict below-12-GiB process checks. Record outer success separately. An interruption, unsupported activation, invalid receipt, pressure failure or missing guard blocks interpretation.

Use the TurnCommitTrial event and previous-file hash chain with `review.JOBS`. The two extra trace dictionaries remain in the sanitized warm phase under `ready` and `metal`. Require all four then one exact generated IDs, both natural stops, 80 BF16 planes at pitch 17,664, and matching active hashes for 16,388 and 16,415 rows. Detached post-return checks run every time. Both final audit jobs independently verify those roots at their live boundaries. Only after independently authenticating the complete series, pass the six sanitized events, registration with `proposal` and `build.binary`, and start record to `review.evaluate(records, document, origin)`.

Keep startup, parent ID/text/stop/API, inter-turn gap, worker, actual join, second ID/text/stop/native/API, full conversation, post-return hashing, process launch and reap, CPU work, RSS and footprint. Intervals overlap. Process CPU from main through post-return checking is a work proxy only. Samples miss transients. A signal needs both orders to show a control miss, candidate strictly under 300 ms, and ≥124.070542 ms each of control direct exposure, candidate direct calls inside the parent native window, earlier submission, follow-up text gain and full-conversation gains through text, stop and API. Protect first-turn clocks, idle, process wall and CPU and peak figures. A prewarmed control with no exposed cost cannot support the signal. Even a positive screen gives no causal GPU attribution, tail-rate, general workload or release claim.
