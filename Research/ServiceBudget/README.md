# One check per prediction, bounded receiver cache

**Decision — hold.** The original 32K G64 tail and the four-pair recheck screen both failed. Agent A reproduced its wrong answer in all 108 loaded processes. No candidate result, authorization, or product change follows from this offline check.

Run these checks from the repository root with Python 3.10 or later.

```sh
D=Research/ServiceBudget
python3 -I -B -S "$D/audit.py"
python3 -I -B -S "$D/stage.py"
python3 -I -B -S "$D/test_budget.py" -v
python3 -I -B -S "$D/test_contract.py" -v
```

The audit calls [ProjectWarmQueueAudit](../../Review/Research/ProjectWarmQueueAudit/audit.py) for the sealed warm screen, first-digit checks and matched tail replay. For [v-screen-32704-01](../../Review/docs/prefill/project-cycle2/evidence/v-screen-32704-01/data/) it uses the externally pinned plan in place of recreating the tokenizer inputs and runs the original [veto replay](../../Review/Research/ProjectPathCheck/veto.py) over all 16 launches. Source, schedule, raw files and exact report must agree. The output contains digests and aggregates only.

## How much room is there?

For each original loaded row, take its wait through first visible text, subtract its own submit-to-pickup interval and add back the smaller of that interval and an assumed queue ceiling. Rerank all 100 at each ceiling. This keeps sender wake, service, late cases, arm order and idle observations unchanged. Integer bisection checks both the last passing nanosecond and the next nanosecond. No component quantiles are added.

| Clock | Actual idle p95 | Actual loaded p95 | Largest passing queue ceiling on these rows | Sensitivity at 20 ms |
| --- | ---: | ---: | ---: | ---: |
| Signal to visible, ms | 235.135417 | 287.178750 | 23.919749 | 254.729209 |
| Submission to visible, ms | 235.135417 | 287.169000 | 23.928583 | 254.720375 |

The threshold was 258.648958 ms. All 100 actual loaded waits missed it on each clock. Even the shortest queue took 47.282625 ms. The 20 ms assumption leaves two misses and 3.919749 ms of scheduled slack at rank 95. One miss survives a zero queue. Actual pickup can change service and future idle measurements can change the threshold. These are sensitivity calculations, never a predicted score.

## Why spend the only check later?

In all eight loaded veto processes the real inbox receipt arrived inside encoding of the signalled ordinal. The final encoded timestamp followed receipt by 129.875–170.250 µs. Four recheck requests reached pickup in 4.097–4.523 ms. In contrast, the 100 original loaded waits each included one extra prediction. The original warm clocks alone cannot prove receipt preceded commit. A later submission can still miss a final hint.

The recheck arm also made **108 extra hints in B** after chat had been served by A, 27 per launch. These followed B's first callback and every observed process peak. Removing them cannot explain away a peak. [ChatTailControl](../../Research/ChatTailControl/README.md) proposes a timed notification and [GenerationInterrupt](../../Review/Research/ProjectGenerationInterrupt/README.md) adds an intermediate hint. This design moves the ordinary hint. No timed wait or new hint is added.

## Where the memory gate failed

All tied maximum sample timestamps in 100 warm and eight veto loaded processes lie between B's begin and first callback. The preceding B poll was 30–38 for warm and 34–37 for veto. Each timestamp denotes sweep completion, rounded to µs. A sweep can cross a phase. These endpoints localize a useful measurement window but cannot locate a kernel or prove allocation lifetime.

The veto maximum comparison preserves the registered absolute gates. Values below are recheck minus old in bytes.

| Mode | Sampled estimate | Lifetime RSS | Lifetime footprint | MLX peak |
| --- | ---: | ---: | ---: | ---: |
| Alone | +8,388,584 | +8,404,992 | −2,916,304 | 0 |
| Loaded | +3,473,480 | +573,440 | +524,360 | 0 |

All five rises count. No veto ran during idle. The corresponding maximum pre-request RSS and footprint were already higher by 8,421,376 B and 8,388,584 B after preload. Loaded maxima occurred in launches 04 and 05 after B polls 34 and 35. Their sampled difference equals the dirty-column difference. It also equals 2,949,120 B for one layer's 2,560-row private pitch plus the 524,360 B lifetime footprint difference. This is consistent with sampling at different phases. The lifetime peak has no timestamp. No causal allocation can be subtracted. All 108 loaded MLX peaks were 10,748,253,836 B. Keep these counters separate.

## Source comparison

[stage.py](stage.py) renders 44 files in memory. It uses the inventory routine from ChatTailControl without the notification overlay. Input SHA-256 `348c97fe2972419aa1ad33ed8cd2d78eee13301ddcaaf281cbf0ea26148d9dea`, output `cf09fcbf9719762f49a8c75f5a254e45c66eb3d152086d787d64955c853acdc7`. The canonical source already includes the corrected foreground failure path. It differs from the original veto binary. A future comparison needs new controls in the same isolated executable. There is no materializer or launcher here.

* All three modes require the original warmed interactive one-entry initial ring, original ACK, exact 32,704-token synthetic workload and veto command shape. A dedicated process and single serial MLX lane are mandatory. `OS_CHAT_SERVICE_BUDGET=baseline` requires `OS_PROJECT_VETO=old`. Both `moved` and `bounded` require `OS_PROJECT_VETO=recheck`.
* For A, preserve the original seed check before binding and leave the terminal claim after drain. In the moved arms, for subsequent initial predictions only, consult the real inbox at the existing final unqueued, empty-ring gate and omit the earlier check immediately after delivery. The command can be encoded, including its scratch parameter block, but a veto never installs or commits it. Do not advance KV, the token, the queue cursor or the submitted count. The original drain, checkpoints and active state publication remain intact. Resume stays depth two. B always keeps ordinary checks, allowing a genuinely late producer to submit. Joining a single sender is insufficient authority to close other senders.
* [Receiver.swift.in](Receiver.swift.in) acts only after the existing nonblocking join, original receipt resolution, proof that A served the private ticket and actual A resume. `bounded` sets the MLX reusable cache limit to min(original, 192 MiB) around B, restoring it on success or throw. The lower limit is motivated by the separate [capped restore](../../Review/Research/ProjectRestoreCap/README.md). Its effect here is unknown. A non-applicable or late receiver keeps the original route. There is no forced clear, extra GPU synchronization, branch eviction or credit against B's 1,710 MiB required KV, which includes the 112.5 MiB future reserve under 2,560 MiB. The limit affects reusable cache only and can be temporarily exceeded. The getter may swap the configured value on first use. No concurrent setter or other user of this allocator is allowed.

## Checks before a device run

First require native review and negative tests for late arrivals, revoke, cancellation, failed callbacks, wrong receipt, restoration on errors, first/last token and no double delivery. Verify the changed marker `PROJECT_SERVICE_BUDGET` separately. Keep the ordinary event, all clocks, ACK and warm validation. Require exact `variant`, `joined_before_b`, `receiver` and decoder `hints`. On an interrupted A the contiguous count equals the requested ordinal. Without interruption it equals delivered count minus one. Only moved or bounded A may record rechecked steps, on initial depth-one ordinals >1. Reject a discarded step outside that mask. The [receipt contract](RECEIPTS.md) uses the new mask and requires a fresh registration. Do not relabel a prior veto receipt.

For a joined A interruption require six strictly ordered marks at 0/1 (before/after setting), 30/39 (existing B polls), 40/41 (after B, before/after restoration). Each has absolute uptime `at_ns`, phase, limit, active, cached and cumulative MLX peak bytes. Charge all work through return. Require a measured limit change to claim exposure. Empty marks on idle or non-applicability earn no exposure credit.

A small independent screen could use four blocks, triggers 8/16/16/8, all three modes, both idle and loaded, reversing mode order and alternating idle-first. Keep late and negative attempts. Compare moved to baseline for interruption, bounded to moved for memory, and bounded to baseline for the overall decision. Require 20 ms or less queue on each candidate and improvements in both user clocks over baseline, at least three genuine precommit wins across both orders and triggers, and at least 20 ms mean saving on each clock. Limit each background return and full-service regression to 3% and idle mean regression to 1%. Require lower loaded sampled high water in both orders for a memory win, no increase in any registered maximum including idle, <12 GiB sampled, zero misses or swaps, unchanged grants, all IDs, natural stops, all active states and real agent completion. A failed guard remains a failure. No four-pair p95 inference. A separate all-correct profile and fully matched 100 pairs remain necessary for any application claim.
