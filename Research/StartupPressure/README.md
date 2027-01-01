# How much can a shorter preparation spike save?

**Decision.** At 8K prioritize reducing allocations that persist through serialization. A change that only flattens preparation leaves little room to reduce the observed task peak. At 32K a preparation diagnostic has materially more room. Neither panel qualifies a change for service or shows how to prevent system swap.

From the checkout root, run these offline commands with standard Python 3.

```sh
python3 -I -B -S Research/StartupPressure/pressure.py
python3 -I -B -S Research/StartupPressure/test_pressure.py
```

The report emits exact bytes. It pins the public verified summaries for [LaunchFootprint](../../Review/docs/prefill/project-cycle2/evidence/footprint-02/verified.json) and [TightCache](../../Review/docs/prefill/project-cycle2/evidence/tight-01/verified.json). It relies on their prior verification of raw traces and 64 prediction matches per row. It checks complete pairs, phase order, scores, prompt and active-state digests and KV geometry. The two experiments have separate controls. Each has one pair per document and length, with order reversed across documents at each length. The retained correct field counts are 8, 7, 0 and 4 in table order. Exact agreement preserves the original mistakes.

## What the phase samples establish

The final task physical footprint high was first visible at prepared in all eight readers, after multirow evaluation and before the final prompt token. The task RSS high first appeared at serialization or scope exit. Logical reservation raised the footprint high by at most 32 KiB. Lazy allocation means the reservation can still cost memory later.

For each run subtract the larger of the pre-preparation high and the largest **current** footprint observed after prepared from the final task high. This gives an optimistic ceiling on task peak savings if earlier and later memory use stays fixed. Unobserved later peaks could lower that ceiling to zero. The gap at preparation return alone overstates the opportunity. All table sizes are MiB, rounded.

| Input | Current task peak | Gap at return | Largest later observation | Current ceiling | Original ceiling |
|---|---:|---:|---|---:|---:|
| 8192 dictionary | 1798.74 | 369.23 | 1793.13 serialized | 5.61 | 15.03 |
| 8192 logbook | 1817.36 | 378.83 | 1801.11 serialized | 16.25 | 16.87 |
| 32704 dictionary | 3246.66 | 455.44 | 3058.44 audited | 188.22 | 92.37 |
| 32704 logbook | 3238.55 | 455.44 | 3049.16 drained | 189.39 | 91.11 |

At 8K both readers reached 843.66 MiB of MLX active bytes above the larger preparation endpoint. At 32K the current reader reached 1044.94 MiB versus 897.34 MiB originally, and cached 201.94 MiB more at prepared. These observations cannot identify an allocation owner or recoverable scratch. MLX, task footprint, RSS and sampled process estimates overlap and peak at different times. The ceiling applies only to task footprint. A shorter transient could still matter to early pressure.

## Independent reservation comparison

Stock capacity was 427.5 MiB at 8192 and 1485 MiB at 32704. Removing 1024 spare rows at 46080 bytes each saved 45 MiB of logical KV capacity in every pair. Tight minus stock observations follow.

| Input | Sampled process peak | Task footprint peak | Lifetime RSS |
|---|---:|---:|---:|
| 8192 dictionary | −37.22 | −35.44 | +3.06 |
| 8192 logbook | −53.09 | −46.80 | −13.03 |
| 32704 dictionary | −47.52 | −47.45 | −5.23 |
| 32704 logbook | −74.70 | −74.70 | −32.53 |

The first 8K pair fails a no-RSS-increase requirement. Variation beyond 45 MiB cannot be assigned to KV alone. There is no repeatability estimate or evidence of persistent session safety.

**Next diagnostic.** In a separately approved single-request study compare stock and tight reservations on the same reader, reversing order on repeats. Use identical observations from ready through serialization and exit, including existing chunk boundaries without adding waits. Track task footprint at serialization alongside its high, lifetime RSS and sampled process peak. Require matched predictions, scores and active state, complete coverage, lower task and process peaks and no RSS rise per pair. Preserve every failure and all existing admission and swap guards. Keep the standard engine, fallback and qualification controls unchanged.
