# Why the 32K warm tails missed

**Hold both G64 profiles.** Time in the queue accounted for most of the extra wait on the two requests at the 95th percentile. The overdue prompt sender and the generation race require different interventions. Faster handoff after a decode pause request cannot fix the generation result. Improving only the sender cannot fix the prompt result on the existing recorded boundaries. No new executable or performance claim follows.

## Reproduce

Run these checks from this directory with Python 3.10 or newer.

    python3 -I -B -S test_breakdown.py -v
    python3 -I -B -S breakdown.py | shasum -a 256
    python3 -I -B -S breakdown.py --pairs | shasum -a 256

The eight tests include exhaustive comparison of the interval solver with finite enumeration, anti-correlated clock components, mismatched records, a one-nanosecond boundary, missed opportunities, input drift and a real offline replay. Expected summary digest is `bd124cb57f146fdc185b95f6fd8be81ecadbce1f20000514e2592ffcefa70845`. The detailed digest is `bc33f9c5612402c320df574dd3207faaf45ecb3fd072d7f86c1dddf1fa149359`. The detailed option retains the index, order, observed times, outcome and work for each matched pair. It emits no predicted or prompt IDs.

[replay.py](replay.py) pins each published index, plan and registry for the [16-process screen](../../Review/docs/prefill/project-cycle2/evidence/w-screen-32704-01), [prompt](../../Review/docs/prefill/project-cycle2/evidence/w-prompt-32704-01) and [generation](../../Review/docs/prefill/project-cycle2/evidence/w-generation-32704-01) tails. It verifies all data hashes, reconstructs schedules and checks the exported reports against WarmEligibility, WarmReview, the original study verifier and VisibleCallback. As in ProjectWarmQueueAudit, this relies on frozen tokenizer-dependent registration, control IDs and grades. It cannot regenerate prompts or independently decode a new answer. Both tails use the same binary but different ring depths, two for prompt and one for generation. Combine neither panels nor orders to change the original score.

## Measured results

100 matched idle/loaded pairs per panel. Wait ends at the first visible digit. Scheduled wait starts at the deadline or callback signal. Submitted wait starts at the actual detached producer submission. Both use the same idle wait for a given profile. Apply the original nearest-rank test with an integer threshold of floor(11 × idle rank 95 / 10) nanoseconds.

| G64 panel and clock | Idle p95 ms | Loaded p95 ms | Ratio | Over horizon of 1.10 × idle p95 | Required p95 reduction ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt scheduled | 235.877041 | 294.660375 | 1.24921 | 66 | 35.195630 |
| Prompt submitted | 235.877041 | 284.654875 | 1.20679 | 55 | 25.190130 |
| Generation scheduled | 235.135417 | 287.178750 | 1.22133 | 100 | 28.529792 |
| Generation submitted | 235.135417 | 287.169000 | 1.22129 | 100 | 28.520042 |

**The same loaded pair witnesses both clocks within each panel.** The idle rank and the corresponding idle control differ. The following numbers all come from the displayed pair, except the separate idle ranking.

* Prompt pair 45, deadline 1,114 ms. Scheduled wait = 10.005500 ms sender + 52.615875 ms queue + 232.039000 ms pickup-to-visible. Its own idle wait was 234.023625 ms, including 234.019875 ms of private service. Loaded service was 1.980875 ms faster. The independently ranked idle witness is pair 93. Across all loaded requests, 77 submissions were at least 10 ms late and 99.990% of total queue time was spent between inbox receipt and the next eligible layer poll.
* Generation pair 40, callback 16. Scheduled wait = 0.009750 ms sender + 52.351542 ms queue + 234.817458 ms pickup-to-visible. Own idle was 232.462458 ms. Loaded service rose by 2.358958 ms. The independent idle witness is pair 0. Of this loaded queue, 43.398583 ms elapsed from receipt to callback 17 and 8.921375 ms from pause request to drain. All 100 agents reached one further callback before pause. This does not timestamp command commitment.
* [breakdown.py](breakdown.py) reconciles each percentile gap as that loaded witness's component differences against its paired control plus the matched idle minus ranked idle. It never adds component percentiles. Both execution orders independently exceed 1.10 on each clock. The matched mean private service differences are −1.058 ms and −3.241 ms respectively. Real service outliers remain charged.

Both reproduced all 400 active states per panel, including A’s wrong answer on all 100 loaded calls in each. B and chat were exact every time. Zero three-way successes. Correct work per loaded service minute was 2.0392 and 2.0543, retaining the full cost of A. Each panel contains 2,100 A, 2,800 B and 700 loaded chat predictions including stops. No cancellation or deferred case occurred. Controls verify this synthetic workload only.

The recorded KV maximum required was 1,793,064,960 bytes with a 2,684,354,560-byte cap. Loaded sampled process maxima were 11,341,007,080 and 11,765,385,616 bytes. The process, MLX, task footprint and RSS maxima are distinct. Eight prompt and nine generation direct controls had zero in-service samples. No new swap-out was observed inside a child. Between matched launches the system counter rose in three prompt pairs and one generation pair. The audit retains those gaps and all scores. Independent fresh processes cannot establish unsampled memory, cancellation, isolation under new inputs or sustained throughput.

## Conditional falsifiers

The following are bounds on the recorded timelines only. **They provide no timing credit.** Actual changes may alter service, poll times, wakeup, idle controls, allocator behavior and background work.

1. In generation, even removing all time between the existing pause request and pickup leaves rank 95 at 279.680250 ms scheduled. Every row still misses. Receipt-to-next-callback takes 88.93% of observed queue time. Measure a change *before* submission of the next expensive command. The [existing precommit work](../../Research/ServiceBudget/README.md) found opportunities but missed its memory comparison. Do not waive these failures or repeat that implementation here.
2. For each panel recompute all 100 waits with each queue individually clipped at a common ceiling. The largest passing cap under the original prompt submission delays and service times is 1.932329 ms scheduled, versus 11.940370 ms from actual submit. A 10 ms clip leaves nine scheduled and five submitted misses. Generation allows 23.919749 ms and 23.928583 ms respectively. This cap is a property of the specific clipped traces, not a necessary deadline for every future job.
3. Prompt-only sensitivity uses the [mutex poll](../../Research/ProjectSession/LiveInbox.swift#L311) and [completed layer boundary](../../Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift#L646). First hold the real receipt time. Then separately allow instantaneous delivery at the due time, including reselection among all earlier recorded polls. The second case advances only 16 pickups and still misses 50 deadlines at the original boundaries. This credits the earliest possible pickup and preserves each observed service duration.
4. To test adding free common phase positions within layers, set L and R to the adjacent recorded polls spanning receipt, counting inbox opening as the first left boundary. Let D be the scheduled deadline plus the 1.10 allowance minus that row's actual service. An existing hit needs no help. If D precedes receipt, even immediate pickup cannot help. For other misses the allowable normalized position lies in the closed interval [(receipt−L)/(R−L), (D−L)/(R−L)]. The solver searches every possible choice of k common positions with rational arithmetic. Sort by earliest right endpoint. Either leave that interval uncovered or move a covering point right to the endpoint without losing any later intervals that it covers. Recurse on the rest. Only the lower bounds are emitted. No learned offsets are used.

| Additional positions per layer | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Minimum scheduled misses, observed sender | 66 | 32 | 9 | 6 | 5 | 4 |
| Minimum scheduled misses, instant at deadline | 50 | 8 | 5 | 4 | 3 | 3 |

At most five misses fit rank 95. Four of the original scheduled misses cannot be repaired even with immediate pickup at receipt. This rejects the fixed-phase-only hypothesis through three extra positions under frozen timings. It does **not** prove that variable-duration operations behave like fixed fractions or that any larger number of cuts is usable. It assumes no synchronization, scheduling, or memory cost. The actual [8K extra-poll screen](../../Research/PollingWindow/README.md) failed completion and memory.

## Decision for a future authorized owner

Prioritize the precommit test on a quality-correct profile with a separate fresh baseline. A depth-one unsubmitted-command check can address the callback race. [DynamicDecode.hpp](../../Sources/OscillaEngine/DynamicDecode.hpp#L80) must preserve the original receipt, queued work, cursor, authority and post-drain claim. Count the attempt, discard, request, completion and resumed callback separately. A real request after commit still waits. Preserve the original A/B questions and correct K32 controls with separately measured idle and loaded trials. No G64 timing transfers to K32.

For prompt, do not spend another full panel on a timer-only change or a uniform four-way polling sweep. A combined sender and pickup budget of 11.540495 ms would leave exactly the recorded service p95 within its historical threshold if every request respected that budget and service stayed unchanged. This is a design constraint only. The minimal discriminating test would first record the original detached [producer](../../Research/ProjectSession/InteractiveProducer.swift#L68) wait entry and wake, actual offer and mutex receipt, start and end of already-required layer work and the first eligible pickup. Compare a strict cancellable producer timer against the original on the same scheduled deadlines, without exposing future deadlines to the reader, adding sleeps, or speculating on unsubmitted data. Stop if a genuine preemptible or async boundary and producer together cannot credibly approach that budget. The timer alone is ruled out above.

For any later comparison retain first delivered and visible IDs, all waits, natural stops, active digests, owner and revocation checks, direct controls and the entire A/B completion horizon. Require no rise in any memory maximum, strict sub-12 GiB sampled memory, full KV reserve, no missed samples or swap and at most 3% background slowdown. Keep failures and off-window receipts. Both independent 100-pair clocks and all job grades remain mandatory. No dispatch is supplied.
