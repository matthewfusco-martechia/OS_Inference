# Completed correct work on paired combined queues

Run from the review root with Python 3.10+ and the standard library. The default command reads the two sealed combined smoke packages in [the public evidence directory](../../docs/prefill/project-cycle2/evidence/). It never looks for open captures. To evaluate a completed screen, pass its sealed data directory and the externally registered digests for plan.json and registry.json.

~~~bash
R=Research/ProjectCorrectThroughput
python3 -I -B -S "$R/test_review.py"
python3 -I -B -S "$R/review.py"
python3 -I -B -S "$R/review.py" --sealed "$DATA" "$PIN" "$STAMP"
~~~

For integration use `runpy.run_path(str(path))["review"](data, pin, stamp)` or `smoke(n)`. The returned dictionary includes raw indices by matched workload, excluded indices, totals per arm and, for a screen, separate workload results. Plan pins bind the stock G64 binary, fixture hashes, budget and exact commands. The screen pins derive from each smoke plan by substituting only the profile and the [frozen schedule](../ProjectCombinedCheck/design.py). The seal must come from an independently verified study.

The checker authenticates every archived file. A private instance of the [original audit](../ProjectCombinedCheck/audit.py) replays the clocks, stop and control comparisons, state, admissions, dispatches, process observations and summary. Two inputs come from the sealed study and pinned synthetic manifest in place of local tokenization. They are the original control scores and prompt metadata. Plain decimal answer correctness is also checked from the pre-stop IDs. This cannot independently decode arbitrary tokens or repeat the primary post-stop privacy check. A late visible event that needs tokenization is rejected.

## Counting

Only smoke indices 09–12 and screen indices 10–41 contribute. Every workload must have all four switch settings. The first bit requests sharing where permitted, the second prioritizes chat. Each queue consists of A, B or an unrelated second agent, and a private ticket. Fresh controls, forced answers, the cancellation exercise and the extra unpaired smoke case contribute no timed work.

* `service_ns` spans the first agent's request clock through the last call's return. `last_callback_ns` ends earlier at the last emitted ID. The [original comparison](../ProjectOutcomes/paired.py) uses that earlier endpoint. `process_ns` covers launch through exit, including model setup, audits and acknowledgment. Each is a sum across the arm's matched queues, excluding time between processes.
* Agent, chat, combined job and complete-triple rates divide **exact, stopped** answers by **all** service or process minutes. The corresponding nanoseconds per correct result also charge every failure. Zero successes yield a zero rate and null time per success. Queued waits can overlap and are never added to the elapsed denominators.
* `primary_exact` preserves the original exact count. The secondary outcomes `correct`, `wrong` and `truncated` partition attempts. The first two require an actual stop ID, including a stop at ID 64. `capped_exact` counts exact replies among truncations. A triple is truncated if any member lacks a stop, correct if all three stop and are exact, otherwise wrong. For every group, `primary_exact = correct + capped_exact`.
* For correct completions only, `mean_correct_stop_latency_ns` measures arrival through the actual stop callback. `mean_correct_latency_ns` measures arrival through the call's return, including the in-call audit. A triple begins at the first agent clock and ends at the latest corresponding callback or return. Both clocks keep any projection delay and nested ticket wait. Neither estimates a stop from an average token rate. The elapsed denominators still include the full service or process time.
* Failed job service counts that call's occupancy, subtracting any nested chat from A once. Failed triple service counts the full unsuccessful queue. Gaps between calls include any admission denial, owner release and retry setup. A rejected B admission has zero callbacks. Its time is charged once and the delivered B response is scored once.
* Memory fields are bytes. Required KV includes the protected reserve on background admissions. Rejected sizes never became allocations. Retained capacity is the final committed allocation at audit. The sampled process peak can miss transient spikes and differs from the MLX high-water mark. At 32K both unshared modes retired A before B, so their final two-slot allocation cannot establish a saving against three retained slots.

## Interpreting the registered screen

`workload_design` uses the same second-agent, chat, trigger keys as `panels` and `by_workload`. The two second-agent choices are compatible B and an unrelated private request. Only B can reuse a prefix. Each of the eight workloads has four matched switch settings. These labels describe the registered plan and pinned natural A control. They supply no measurements of a new screen.

| Trigger | Chat length | Switch order | Pre-stop A IDs still to emit at 8K | At 32K |
|---|---|---|---:|---:|
| read-250 | short | 00 11 10 01 | before first ID | before first ID |
| read-1250 | long | 00 11 10 01 | before first ID | before first ID |
| decode-8 | long | 01 10 11 00 | 19 | 12 |
| decode-20 | short | 01 10 11 00 | 7 | 0 |

At 32K the incorrect A control stops at ordinal 21. The decode-20 arrival therefore occurs at the **terminal boundary** after its final pre-stop ID, with only the stop left. B and A's return can still be pending. At 8K the same ordinal falls during the answer. The output records `arrival_boundary`, `agent_a_stop_ordinal` and `agent_a_prestop_ids_remaining` (null for read triggers). For the screen, `phase_order_confounded` is true because the switch order reverses between read and decode. Comparisons across phases cannot isolate a phase effect from execution order.

## Sealed smoke observations

Each row represents a single matched workload per arm, with one private ticket arriving at 250 ms. Rates are descriptive. These observations cannot establish sustained arrival capacity or p95.

| Prompt | Arm | Correct jobs | Return s | Process s | Correct/min return | Correct/min process | Failed job service s | Retained MiB | Sampled GiB |
|---|---|---|---|---|---|---|---|---|---|
| 8,192 | 00 | 3/3 | 20.853 | 24.145 | 8.63 | 7.45 | 0 | 787.5 | 9.75 |
| 8,192 | 11 | 3/3 | 14.770 | 17.900 | 12.19 | 10.06 | 0 | 517.5 | 9.58 |
| 32,704 | 00 | 2/3 | 112.876 | 116.694 | 1.06 | 1.03 | 56.731 | 1462.5 | 10.53 |
| 32,704 | 11 | 2/3 | 57.049 | 61.264 | 2.10 | 1.96 | 50.517 | 1597.5 | 10.77 |

All four 8K queues succeeded in full. Every 32K queue reproduced the independent control's wrong A answer. The complete-triple throughput was zero at 32K, even with both switches enabled.
