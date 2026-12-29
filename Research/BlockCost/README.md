# Which part of fresh first-ID wait is worth changing?

**Keep the current fallback.** For a modest incremental gain, test whether the
split itself consumes the opportunity. A schedule that only overlaps two
unchanged calculations cannot meet the 60% objective at either length.
That goal would require a large increase in effective throughput across the
matrix work as well as attention.

From this folder, Python 3.10+ and the checked-in public Review
tree suffice. There is no model, tokenizer, build, device or queue entry point.

~~~sh
python3 -I -B -S test_plan.py -v
python3 -I -B -S plan.py | shasum -a 256
python3 -I -B -S plan.py
~~~

Expected JSON SHA-256 is `4fd366ee2b873f9dbe24558790e496d307916214b8d329d3c984fbbd06657ca6`.
The eight paths and digests are in [plan.py](plan.py). The script checks
the [AC-02 summary](../../Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json),
the two published command timelines and verified profile totals, the
[instrumentation labels](../../Review/scripts/first_read/project_gpu.swift),
[per-role measurements](../../Review/Research/ProjectSpeedFrontier/report.json)
and [band schedule](../../Review/Research/ProjectRequestSchedule/report.json).

## What is measured

| Fresh IDs | 8,192 | 32,704 |
|---|---:|---:|
| AC-02 mean prepared first ID, original → current | 10.320 → 8.255 s | 54.256 → 45.091 s |
| Largest individual device command class | Gate + up | Causal attention |
| Its share of the separate profiled wait | 43.68–44.24% | 34.96–35.73% |
| Further seconds to remove for 30% below original | 1.030 | 7.112 |
| Further seconds to remove for 60% below original | 4.126 | 23.389 |
| Extra 3% of current | 0.248 s | 1.353 s |

All four paired observations per arm and length remain in their arithmetic
means. These are after-load, zero-reuse G64 waits on the AC M5 Pro. Matching
1,024 predictions and four detached audits does not resolve bad answers.
The panels scored 15/16 and 4/16 fields. There is no completion or quality
credit here. The [arithmetic check](../../Review/docs/prefill/project-cycle2/evidence/parity-01/verified.json) found that SME disagreed with Metal in 448
of 512 words on the first cancellation panel. This retires that numerical
path. The tool consumes no private parity records and assigns it no work.

## What must improve together

For each length sweep all endpoints of 1,521 or 5,577 measured commands. Count
an interval once when it contains any selected work for inclusive accounting,
or only when **all** active commands belong to the selected set for exclusive
accounting. Residual time, idle gaps and work before or after these commands
stay charged. For a required fraction c of the current wait and selected
fraction f, the common service multiplier must reach f/(f−c). Null means
even removing that class leaves no finite solution. Factors are printed in
inclusive then exclusive order.

The tool searches all 31 nonempty subsets of the five dominant command
classes. For each set, take the larger required factor across lengths. Pick
the smallest such common requirement for each number of classes. Under the
exclusive convention the best two classes are attention and gate/up. They
need 1.306× to reach 30% and 8.502× to reach 60%. Adding down reduces the
60% requirement to 2.760×. Even with four classes it is 2.354×. All five
including QKV and O need 2.200×. No single class can reach 60% even with
inclusive credit. Uniform acceleration of five classes covering every
individual observed pair instead of the means would need 2.361× / 2.400×.

These sensitivities assume that the dictionary profiles transfer to AC-02.
The instrumented waits differed by +3.00% / −4.28% from their own clean
controls. Device command clocks can include stalls. Shares are neither
isolated instruction times nor confidence intervals or silicon limits.

## First discriminating comparison after the numerical gate

1. Require the isolated [short correctness gate](../ShortAttentionGate/README.md)
   first. On any compiler, resource or numerical refusal, stop. No reader
   modification follows from a passing synthetic test alone.
2. For all 3 / 15 history shapes compare U, the original full-width
   attention through down, with S, a serial four-band implementation. Keep
   QKV, RoPE, append, physical pitch, expanded K/V, current BF16 rows,
   chunk seams and final singleton unchanged. Measure the entire affected
   block including O, residual, normalization, activation, down, all storage
   and launches, rejoin and completion. Use the same immutable inputs.
   Require exact controls at every boundary including masks, FP32 carries,
   BF16 words and unchanged source ownership. Do not pool unrelated jobs.
3. Let t = S/U − 1. The earlier favorable helper-rate scenario left only
   1.7844 / 3.1385 percentage points of the whole request above a 3%
   screen. Charging a fully exposed tax on the inclusive history-block
   duration exhausts that margin at **2.585% / 3.589%**. At an assumed 3%
   tax, this model projects only 2.713% / 3.515% whole savings. Stop further
   investment if either misses unless a separately verified faster mechanism
   changes the premise. That early rejection assumes the tax survives mixing.
4. Only if justified, test M, the same split with adjacent bands sharing
   one grid. Counterbalance all six U/S/M order permutations, retain each
   result and check each relative order. Sum per-shape median elapsed times
   at fixed representative layers with equal layer multiplicity. Require
   M to beat both alternatives. Against U the required reductions for 3%
   of the whole wait are **4.397% / 3.518%**, using exclusive coverage of
   stages 4–9 on history chunks only. Against S require at least
   1 − (1 − 0.03/f)/(1+t), or **7.181% / 6.328%** when t = 3%.
   A 5% improvement over S with 10% splitting overhead would lose 4.5% to U.
   Additional final residual or join work stays fully charged.

The previous schedule priced portions of gate/up and attention alone. These
thresholds charge the broader affected block and cannot be used as a
substitute for the two-window timing denominator. Even a successful operator
test would still require a separate counterbalanced whole-request comparison,
exact IDs and active state, preserved task failures and fallback, no swap
or memory regression, the original cap and the existing single-device queue.
