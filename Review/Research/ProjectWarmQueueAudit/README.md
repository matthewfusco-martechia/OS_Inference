# What would have to move in the 32K generation queue?

The registered G64 result **missed both 1.10× gates**. The added check locates the wait within the next answer callback, measures the timing needed to move rank 95 and checks continuity between launches. It never changes the original scoring.

## Reproduce

From the review root with Python 3.10+, use the directory containing the sealed plan, registry and raw envelopes. The default parent is the published 16-command depth screen. `--screen` may point to another copy of that same seal.

```sh
D=docs/prefill/project-cycle2/evidence/w-generation-32704-01/data
python3 -I -B -S Research/ProjectWarmQueueAudit/audit.py "$D"
python3 -I -B -S Research/ProjectWarmQueueAudit/test_audit.py -v --tail "$D"
```

`audit(tail, screen=None)` returns aggregate JSON. Omit `--tail` on the test command for synthetic tests alone. The two externally fixed plans and registries are in [audit.py](audit.py). The link, command inventory, raw per-run checks, memory samples, summary, matched orders and first-digit timing are recomputed with [WarmEligibility](../ProjectWarmEligibility/check.py), [the original study](../ProjectPathCheck/sender_study.py), [WarmReview](../ProjectWarmReview/review.py) and [VisibleCallback](../ProjectVisibleCallback/review.py). This check uses the registered inputs, decoded grades and controls as pinned. It does not regenerate prompts, decode again, inspect model files or require a device. The original registration and answer review remain prerequisites. It is deliberately limited to this completed cohort.

## Results

100 repeated pairs use separate fresh processes, a common private preload and a reset. One arm serves private chat alone. The other interrupts A and then runs B. The generation signal occurs on A's eighth or sixteenth callback, with 25 of each in each order. All waits end at the first visible digit.

| Clock | Idle p95 | Busy p95 | Ratio | Necessary p95 reduction |
|---|---:|---:|---:|---:|
| Signal | 235.135417 ms | 287.178750 ms | 1.221333 | 28.529792 ms |
| Submission | 235.135417 ms | 287.169000 ms | 1.221292 | 28.520042 ms |

With idle fixed, the integer cutoff is 258,648,958 ns. All 100 loaded waits exceeded it. At least 95 must improve enough. The scheduled ratio is 1.2213 idle-first and 1.2318 agents-first. Dropping any registered block of ten leaves 1.2205–1.2293. No pair was excluded. The 98 individual pairs above 1.10× are descriptive. The registered score uses the ratio of the two nearest ranks.

The mean loaded signal-to-visible interval contained 0.0092 ms sender time, 50.0019 ms queued (17.59%) and 234.3000 ms from pickup to visible (82.41%). Mean idle queue and service were 0.0039 and 237.5412 ms. Service consumes most elapsed time. The main **extra** cost under load was waiting for A.

* The actual receipt came before the next A token on every loaded run. Request detection and drain were at ordinal 9 or 17 in all 100 cases. Mean receipt to next A callback was 44.4655 ms (88.93% of queue), then 0.00054 ms to detection, 5.5126 ms to recorded drain and 0.0218 ms to pickup. Sender submission to receipt accounted for 0.00139 ms.
* For each interval the check subtracts that interval on the same row, reranks all 100 and holds every other duration fixed. Eliminating only detection-to-drain would leave 279.703083 ms scheduled p95. Eliminating just receipt-to-next-callback would leave 243.804667 ms, with one row still above the cutoff. These are sensitivity bounds. The records do not establish that the software can remove any given interval.
* For an allowed saving of up to d ns per row, the reduction is the smaller of d and the measured interval. Among rows that could meet the cutoff, take the 95th smallest required saving. Fewer than 95 feasible rows means this intervention alone cannot suffice. For a common proportional saving, rank the exact fractions required on feasible rows. The minimum fraction for the queue alone is 54.50%, or 65.74% if limited to receipt-to-next-callback. The test verifies the integer minimum and its one-nanosecond neighbor. No component p95s are added or subtracted.

All 400 active state, stop and first-digit checks passed, with 6,300 delivered IDs plus 1,400 preload IDs. Zero missed arrivals, cancellations or deferrals. Every A resumed and both agents completed. A matched its wrong reference on all 100 launches and missed all four fields. B was exact on 100/100. Chat was exact on 200/200. No loaded trio was all correct. The loaded panels charged 5,841.35 seconds including wrong completions and delivered 2.0543 correct replies per active minute. This panel checks owner refusal and reference equality. It cannot establish cancellation, distinct-prompt isolation or sustained progress in one session.

Peak loaded sampled memory was 11,765,385,616 bytes (10.9574 GiB). Peak required KV including reserve was 1,793,064,960 bytes against 2,684,354,560. MLX, lifetime RSS and footprint have separate scopes and must not be summed. Nine short idle windows contained no in-service sample. No command reported a swap increase. Between commands, the system counter increased by 188 within a matched pair and by 24 across pairs. The former gap of 1,205.983 s separated the only two waits at least 300 ms. Two within-pair wall gaps exceeded five minutes. These gaps limit interpretation of temporal matching and do not establish the cause of any slow response. The original within-launch guard and all observations stand.

## Where to intervene

In warm revision `a311ca24`, `Research/ProjectSession/InteractiveProducer.swift` lines 40–66 and 99–106 signal a detached sender. `Sources/OscillaEngine/DynamicDecode.hpp` lines 73–112 check the inbox after emission. A miss permits the next complete prediction before the next check. `Metal/MetalBackend.mm` lines 260–286 and 376–387 wait and clear the ring, release wrappers and encode through full logits and greedy feedback. At initial depth one the submitted and waited counts at detection were equal every time. The 5.5 ms host drain interval cannot be assigned to a queued prediction. `Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift` lines 904–942 recheck and serve only after drain. These host clocks cannot locate the exact GPU commit, measure GPU execution or prove an arrival preceded commit.

The [earlier precommit test](../ProjectPathCheck/VETO.md) offers a specific intervention. In the [32K veto screen](../../docs/prefill/project-cycle2/evidence/v-screen-32704-01/data/verified.json) a final inbox hint caught four uncommitted commands and cut mean queue from 49.65 to 4.24 ms. The strict memory comparison failed, including a 3.31 MiB rise in maximum sampled loaded bytes, and A remained wrong. **Hold promotion.** A narrow follow-up could check partway through encoding one still-unqueued depth-one buffer, before acquiring the remaining layer bindings, and retain the final precommit check. This differs from executing partial GPU commands. Discard only with an empty ring and verified unqueued buffer, preserving cursor, seed and private rows. Recheck authorization, cancellation and admission after drain. Preserve the normal full step on late arrivals. Any reduction in transient resources is hypothetical. Require matched idle, original deadlines, exact state and progress, no increased memory maxima and a separate all-correct profile before a new tail claim. The G64 failure and previous veto are permanent for these observations.
