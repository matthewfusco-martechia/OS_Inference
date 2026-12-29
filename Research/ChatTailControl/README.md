# Bounded foreground notification between predictions

**Decision.** Keep this source experiment disabled. The public 32K natural G64 run misses both chat clocks. All 100 loaded answers from agent A are still wrong, despite exact reproduction of its original IDs and state. No candidate was built or timed. A successful scheduling test alone cannot qualify this profile.

## Reproduce from the Concurrency checkout

Run with Python 3.10+ and the standard library. These commands read the reviewed evidence and source, render in memory and create no worktree files.

```sh
D=Research/ChatTailControl
python3 -I -B -S "$D/audit.py"
python3 -I -B -S "$D/stage.py"
python3 -I -B -S "$D/test_control.py" -v
```

[Audit](audit.py) reuses the [sealed warm replay](../../Review/Research/ProjectWarmQueueAudit/audit.py) and first-digit checks for [the 100 matched pairs](../../Review/docs/prefill/project-cycle2/evidence/w-generation-32704-01). Both orders and both sender triggers have 25 pairs per cell. All 200 processes, 400 first digits and 400 active digests remain in the result. No cancellation occurred. The separate tests use in-memory synthetic events, including a slow successful wake, a cancelled receipt and a changed command count.

| Start of wait through first visible digit | Idle p95, ms | Loaded p95, ms | Largest passing wait, ms | Gap, ms |
|---|---:|---:|---:|---:|
| Scheduled signal | 235.135417 | 287.178750 | 258.648958 | 28.529792 |
| Actual submission | 235.135417 | 287.169000 | 258.648958 | 28.520042 |

These are independent nearest ranks. Both thresholds use the floor of 1.10 times the respective idle p95 in ns. Every loaded observation exceeded both cutoffs. Agent A and B completed 100 times each. Their enqueue-to-return p95 values were 53.781 s and 59.933 s. B and all 200 chats were correct.

All 100 detached senders returned from submission **7.125–22.000 µs after the triggering callback began**. In every case A requested interruption one prediction later, at 9 or 17. Mean time from receipt to the next A callback was 44.466 ms, followed by 5.513 ms mean from native request to drain. Loaded mean submission-to-pickup was 50.002 ms. Private service averaged 234.300 ms loaded and 237.541 ms idle. This localizes one large, repeated interval. The existing clocks cannot identify the precise instant A inspected the inbox or committed its command. Adding component p95 values would be invalid.

## Native hypothesis and limits

An authorized foreground sender can become runnable when an agent delivers text. The original single poll can race that producer. Give the sender one brief chance to notify the lane **before** the next prediction is encoded. The [earlier mid-encode and precommit checks](../../Review/Research/ProjectGenerationInterrupt) discard unqueued work. Precommit alone already reduced mean queue to 4.24 ms in four trials but missed strict memory gates. This alternative leaves command construction and GPU lifetimes untouched. [Prompt polling](../../Review/Research/ProjectPromptPolling) addresses a different phase. The producer, user clocks, prompt work, slot ownership, cache geometry and native command accounting stay intact.

* [Offer.swift.in](Offer.swift.in) uses the real inbox mutex and a new semaphore per attempt. Only an authorized private sender attached to the exact queued outer job may enable it. A valid waiting ticket costs zero wait. While parked, the lane holds no inbox lock. A newly queued ticket, revocation of its subscribed grant or termination of the parent signals the gate. A late signal cannot wake a later gate. The hook sees no trigger, clock from the producer, prompt contents or predicted deadline.
* Only A's first segment with a one-entry ring is eligible. In [DynamicDecode.hpp](../../Sources/OscillaEngine/DynamicDecode.hpp) this is after the callback returned, before encoding and with no outstanding command. The ordinary drain, checked terminal claim, ledger, independent private history and resumed two-entry ring remain unchanged. No command is discarded. Neither solo nor B subscribes.
* Each opportunity requests up to 50 µs, at most 40 attempts and 2 ms total per A. Debit the larger of the allowance and elapsed wait through reacquiring the mutex, capped at the remaining budget. Real timer or scheduling overshoot can exceed the cap. Keep the full elapsed wait, reject an elapsed sum above 2 ms and include all costs in completion. Ordinary polls continue after expiry.
* A notification never claims a receipt. Parent cancellation or authority loss fails through the existing post-drain error path. A cancelled child loses its queued state or publication right. Only the existing unclaimed off-window disposition allows direct fallback. A rejection, cancellation or incomplete command cannot count as a successful sample. A stopped screen keeps its failure and partial work, with no substitute command.

The first 1,200 recorded callback-to-next-token intervals totalled 63.201 s. Placing 50 µs at each start spans only 60 ms, **0.095%** of those original clocks. This is a narrow hypothesis about callback-adjacent demand. It gives little basis for expecting benefits to arbitrary arrivals mid-prediction. The audit assigns no hypothetical speedup. Timeout precision, contention, Swift compilation, native cancellation races and energy remain unverified.

## Bounded next test for the queue owner

[stage.py](stage.py) pins the 44-file native inventory at checkout `f8b693c` and checks the generated digest. Only a separate, new operator slot supplied to `--out` materializes source. The slot's generated build script restricts its arguments to the pinned Xcode dependency tree, variant `tail`, mode `warm`. Before any measurement, require independent compiler and Release object verification, model and fixture binding, exclusive AC supervision, and actual cancellation/revoke tests before wake, after wake before claim and after four child IDs. Check no private publication, no duplicate dispatch or resume, correct committed hashes and unchanged reserve. Simulated failures here check evidence handling only.

[policy.py](policy.py) supplies `Tail` to the reviewed [sender study](../../Review/Research/ProjectPathCheck/sender_study.py) via `Study(ctx,Tail)` with an explicit generated source slot. Keep the externally pinned plan, binary and final seal. The new marker is `PROJECT_CHAT_TAIL ` followed by the original warm record plus `variant` and each decoder's `offers`. Absolute timestamps end in `_ns` for spawn-relative conversion. Allowances are durations in ns. No registration or device runner executes in these scripts.

Both variants use the same binary, preload/reset, zero initial retained state, ACK and `OS_PROJECT_WARM=1 OS_PROJECT_WARM_RING=one`. Only `OS_CHAT_TAIL=control|notify` differs. The fixed 16 processes balance solo and loaded order, and both variants per trigger at ordinals 8, 16, 16, 8. No scheduler sees which callback triggers the sender. The original sender signal starts scheduled latency even when the producer runs late. Actual submission starts the second clock. Direct or late cases stay visible and cannot earn an interruption win.

The screen requires all 504 delivered IDs, 32 active digests, original authority, 2,560 MiB KV ceiling and protected chat, zero swaps or missed samples, strict peaks below 12 GiB and no increase in either mode's maxima for sampled, lifetime RSS, lifetime footprint or MLX memory. Require successful service and resume on all loaded runs. Each pair limits slowdown to 3% on A enqueue-to-return, B execution, overall background completion, last ID and full measured service. Solo means may regress by at most 1%. Require timely new notification and improved queue and both user waits on at least three of four comparisons spanning both orders and triggers, at least 20 ms mean savings on each metric across all four and at most 20 ms queue on every candidate. An already queued receipt or late wake receives no notification credit.

Even if this passes, retain the 24/32 quality result including eight wrong A answers. No p95 or release credit follows from four comparisons. A later qualified build would need its own matched 100-pair test with unchanged deadlines, every arrival and both 1.10× checks.
