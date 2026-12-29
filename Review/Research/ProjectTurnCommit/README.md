# Can a short follow-up return without evaluating after its stop?

**One bounded candidate for synchronous response completion.** Narrow just the first native submission window of the existing aligned BF16 follow-up. The policy has no knowledge of the next token. It can remove one entire unused prediction when the first native result is a natural stop. No measured speedup, new first-token gain, release eligibility or claim about longer answers follows.

## Why test this instead of a fresh-prompt layout?

The [packed route](../../docs/prefill/m5-packed/README.md) already expands affine4 directly into shared tiles. The [unified experiment](../../docs/prefill/m5-unified/README.md) fused gate/up/activation for the long path. [Compressed attention](../../docs/prefill/m5-attention/README.md) already tried expanding once for five heads and a single-pass history conversion. The [MPS view](../ProjectMatrixNext/README.md) stopped at an alias guard, and the [contiguous retry](../../docs/prefill/project-cycle2/evidence/contiguous-01/verified.json) failed numerical comparison. [Panel locality](../ProjectFreshArchitecture/README.md) missed both orders. [FFN command pricing](../ProjectGateWork/README.md) suggests reductions of 4.59% / 6.18% in gate/up and down alone are needed for 3% off the 8K / 32K waits. Choosing the fastest observed execution at matching shape and layer would yield only 1.39% / 2.01% overall. These observations do not establish a chip limit. They supply no new exact prepack or fused-dequant candidate worth a rerun.

## Measured scope

The [aligned comparison](../ProjectFollowUpReview/README.md) missed its 300 ms visibility target at 424.071 ms. The [subsequent sealed diagnostic](../../docs/prefill/project-cycle2/evidence/follow16-01/verified.json) contains one parent request of 16,384 prompt IDs and four delivered IDs, then a follow-up reusing 16,388 rows with 26 new IDs. All three follow-ups emitted the exact expected one-ID answer. Offsets begin before preparing the second prompt. The observed first visible text therefore includes the complete correct text. The response has yet to confirm a natural stop at that instant.

| Process | First visible correct text | Stop confirmation | Native return after drain | After visible until native return |
|---|---:|---:|---:|---:|
| Instrumented 0 | 665.871 ms | Unknown | 840.795 ms | 174.924 ms |
| Stock 1 | 202.251 ms | Unknown | Unknown | Unknown |
| Instrumented 2 | 199.036 ms | Unknown | 380.402 ms | 181.366 ms |

Native return follows the stop callback and precedes the final synchronous API return. Neither exact stop nor API completion is timed in these records. The post-visible interval includes essential EOS evaluation, checks, and speculative work. It is a deliberately loose ceiling before subtracting essential work. There is no justification for assuming equal per-command times or attributing the entire interval to the second submission. The original first-visible miss remains independent.

## What changes

Use the public source checkout at `a21dc7fac2ce96e5e376af82a3367e11bbeb2167` and the [follow-up stage](../ProjectFollowUpReview/stage.py). The new [overlay](window.py) renders only in memory.

* At OscillaSessionKit/Oscilla.swift lines 48–66 a natural stop returns false to the native emitter before another visible callback. In Sources/OscillaEngine/Engine.cpp lines 135–198 the reader emits the initial MLX prediction, then normally submits two commands before waiting for command zero. A successful wait publishes only the consumed input. Metal/MetalBackend.mm lines 259–284 and 287–388 wait for every remaining committed command at finish. Therefore command one consumes the stop itself on the observed outcome, runs the full model and updates an inactive position.
* With `OS_TURN_WINDOW=1` and only on the registered second call, queue one command initially. If the callback accepts that prediction, resume the original two-command window immediately at iteration 1. A longer answer may expose an additional host-to-device bubble. Stop and cancellation after that point retain the stock drain. An immediate initial stop submits no native command in either arm. The three-slot ring, submitted step indices, numerical operations, active cache publication, prefix and error cleanup stay unchanged. A discarded inactive row can differ. Reuse must never depend on it. No project reader or packed route is changed.
* For this answer, both arms wait once on the follow-up. The control submits twice and the test once. Both publish 16,415 active rows. The parent should issue five commands and wait four times, retaining 16,388 rows in both modes. No special action depends on the answer or stop ID before the model predicts it. Only the CLI for the existing natural fixture is permitted. Off selects the original issue order with identical instrumentation.
* Each turn adds a `window` receipt alongside the old phases. It records actual initial depth, successful submissions, wait count, active cursor, stop ID, stop callback and API return clocks. The start offset from first turn entry provides cumulative latency through the second stop and return, including the gap between turns. Model load and process startup are outside these clocks. The two separate audit processes additionally hash exactly the active BF16 bytes in all 80 cache planes and eight heads, plane then head then row, omitting inactive padding. Hashing occurs after the native drain while the owner arrays are still alive. It is charged to the audit process, outside the timed schedule.

## Offline reproduction

From project-cycle2 with standard Python 3.10 or later. The first two commands use only public replay inputs and synthetic controls. The last two optionally read the pinned public source files. They never read Release objects, hardware, weights or the fixture. No stage is written.

~~~sh
D=Research/ProjectTurnCommit
python3 -I -B -S "$D/window.py"
python3 -I -B -S "$D/test_window.py" -v
python3 -I -B -S "$D/window.py" --source ../project-interactive-check
python3 -I -B -S "$D/test_window.py" --source ../project-interactive-check -v
~~~

The tests exhaust all 2,144 caps and callback cutoffs through length 64. A single physical write disappears precisely when one ID was accepted before a stop and the cap was at least three. The simulation tests issue order, slot reuse and active positions. It cannot verify actual Metal word equality or runtime latency.

## Proposed physical falsifier, pending separate authorization

The module supplies no build or launch command. `compose(native)` returns a map of 15 relative filenames to bytes. Its SHA-256 over the compact sorted JSON path-to-digest map is `c30f35d692af3a9a0bbf85e57935107156f8cf5236daa2349d12c0e86b16f39c`. The required full native source pin comes from [ShuffleEngine](../ProjectShuffleEngine/stage.py), with no shuffle changes.

1. In an isolated, newly registered disposable slot, compile the same five C++ / Objective-C++ objects and module map as ShuffleEngine with the staged header. Link these in place of OscillaEngine.o using the FollowUpReview Swift 5 configuration, its other original Release objects, bundles and the three rendered Swift sources. Do not link another OscillaSessionKit or Engine. Retain the parent Release inventory, source and host checks, fixture hash, aligned model/cache identity, AC and exclusive queue requirements. Authenticate the new binary, complete invocation, stage, object and timing receipts independently. Only the coordinator can authorize that work.
2. Keep the exact FollowUpReview CLI and environment, with mandatory explicit `OS_TURN_WINDOW=0|1` and `OS_TURN_AUDIT=0|1`. Two fresh processes audit off/on, then six timed pairs in off/on, on/off order repeated three times, with audit off. Include all startup observations, process clocks and exit statuses separately. Keep the 120-second child deadline, no swap-outs, strict sampled process peak below 12 GiB and no missed polls. Stop on failure and preserve every attempt. No in-place retry, priming or selection by answer. Retain both new window dictionaries through the parent's sanitization, omit raw IDs of the prompt and raw text as usual.
3. `screen(results)` accepts only a complete independently authenticated series of 14 sanitized two-turn result dictionaries. It checks the parent prompt, output, text, cache geometry and phase identities, requires the two observed stops to match by turn across all processes, and requires each turn's active audit digest to match across arms. The historical records lack a stop ID and state digest. The new control must supply both. This secondary checker cannot attest sample integrity or custody.
4. Require at least five of six faster follow-up API returns. In **both orders** require mean savings of at least 20 ms in API completion and post-stop drain and at least 5% in aggregate API latency. Do not accept a regression in mean first text, natural stop, native return or either cumulative clock. Report all visible misses, including those beyond 300 ms, regardless of a drain win. A pass warrants testing longer natural answers for the restart penalty. It confers no qualification for new documents, approximate matching, shared sessions or release.
