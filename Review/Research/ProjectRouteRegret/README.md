# Does blind route selection beat a fixed length table?

**No on AC-02.** The alternative assigned to each length was faster in every measured pair. A chooser with the answer and both future clocks could do no better than that table on this panel. The evidence does support testing a fixed profile on independently eligible requests. It confers no live authority. Keep the existing policy and its resource checks.

## Offline replay

From the research root on Python 3.10 or later, run

```sh
python3 -I -B -S Research/ProjectRouteRegret/regret.py
python3 -I -B -S Research/ProjectRouteRegret/test_regret.py -v
```

[regret.py](regret.py) uses the unchanged [RouteEvidence](../ProjectRouteEvidence/generate.py) and [ColdAdmission](../ProjectColdAdmission/replay.py) Python readers, including [AdaptiveLaunch.setup](../ProjectAdaptiveLaunch/launch.py#L33). They verify the frozen [AC-02 panel](../../docs/prefill/project-cycle2/evidence/ac-02), clocks, samples, headers and all 16 calibration tickets. The [model mapping floor](../ProjectRouteBudget/result.json) and [native policy](../ProjectAdaptiveDispatch/Policy.cpp#L50) are pinned. No compilation, driver, optimizer, tokenizer or checkpoint is required. The tests reproduce [report.json](report.json), inject held losses and crossed slots, alter parity and safety fields and check byte boundaries.

## Prospective rule and stress tests

Use one calibration history per exact device, power, declared RAM, model, tokenizer, pair of builds and settings, execution profile, length, width, cache format and allocation. The history must consist of distinct completed matched pairs verified outside the ranker. With fewer than two pairs or any tie or loss, prefer the original. Otherwise prefer current. Unknown profiles return to existing policy. A measured breach defers comparison. A preference is conditional on separate authorization, full identity and resource gates.

The ranker consumes only this profile and earlier paired waits and veto floors. No prompt hash, document, output, correctness, order, slot or future sample is available. The two-pair minimum lets a calibration exercise a second observation. It is an exploratory rule and does not lower the native requirement of four wins or extend its prompt allowlist. All calibration rows passed exact ID, sample and score-parity validation before ranking. The experiments reuse a known panel, so they cannot establish generalization.

* **Document holdout** trains on the other document's two pairs. **Order holdout** trains on the two pairs with the opposite first arm. These are offline partitions. Their training rows may appear later in physical time. Neither feeds a held clock into its own choice.
* **Both axes withheld** restricts calibration to the other document in the other order. Only one pair remains. The chooser reverts to original in all four cells.
* **Chronological replay** starts with no calibration at each length and adds a pair only after both arms finish. Only this test respects the recorded calendar order throughout. A one-arm service cannot observe both waits. Independent calibration would have to supply them. The replayed choice omits the cost of acquiring those other arms. Their first-ID waits alone total another 16.547 and 90.282 seconds for the first two pairs, before generation or setup.

| Outcome on four pairs at each length | 8,192 | 32,704 |
|---|---:|---:|
| Original → current mean first ID | 10.320 → 8.255 s | 54.256 → 45.091 s |
| Fixed alternative saving vs original | 20.02% | 16.89% |
| Worst document fold saving | 19.63% | 14.46% |
| Worst first-arm fold saving | 13.28% | 15.56% |
| Worst matched pair saving | 12.88% | 10.19% |
| Smallest matched lead | 1.188 s | 5.134 s |
| Fastest original minus slowest current across this panel | 0.793 s | 4.294 s |
| Chronological saving vs original | 9.58% | 11.55% |
| Chronological excess vs fixed current, sum | 4.310 s | 11.600 s |
| Both axes withheld, excess vs fixed current, sum | 8.264 s | 36.657 s |

Savings use the ratio of summed original and selected prepared-ID TTFT. Deltas are selected minus comparator. Regret is cumulative excess over each pair's faster arm. All times include wrong and truncated replies. The crossed extrema are an observed separation only. They say nothing about an unmeasured reordering. These are fresh processes with zero reused IDs. Loader, route selection and end-to-end display overhead cannot be inferred from these first-ID clocks. Neither faster build meets the 30% or 60% targets.

## Why the dispatcher stays off

**Safety.** For each process take the maximum of sampled estimate, reported RSS and full mapping charge plus actual CLI KV. Keep this veto separate from the 117,964,800-byte chat KV reserve. The KV-only total is 566,231,040 or 1,675,100,160 bytes against the inclusive 2,560 MiB allowance. The process limit is strictly below 12 GiB. The separate illustrative host quota is 12 GiB inclusive. With ColdAdmission's hypothetical 960 MiB of other commitments and 64 MiB of chat scratch, the 32K alternative misses the host quota by 64,373,792 bytes. The original has at most 204,700,640 bytes left. Both arms must fit for comparison.

A newly observed failure of sample-based budgeting occurs when calibration uses current-first pairs and withholds original-first pairs. Even taking the larger peak across **both** calibration arms understates the later held maximum by **7,372,824 bytes at 8K and 18,055,096 bytes at 32K**. Any residual process allowance from the smaller floor through one byte below the larger would pass calibration and fail the held sample. This comparison does not assume a host reservation at either floor. The sparse measurements cannot bound unobserved peaks, cold initialization, simultaneous disjoint scratch or future chat costs.

**Quality.** All 256 forced positions per length matched across the paired arms. Only the separate dictionary binaries compared active cache hashes. No timed active state, logbook state, fallback count or independent hardware attestation is implied. Each arm delivered two correct and two wrong replies at 8K, then two wrong and two truncated replies at 32K. Field scores across repeats were 30/32 and 8/32. Matching errors cannot qualify the routes. More paired data and independently verified bounds remain necessary before live selection.
