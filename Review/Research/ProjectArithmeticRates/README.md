# Could the fastest observed arithmetic rates reach the AC targets?

**Both lengths miss 30% even in this favorable scenario.** Pricing every
operation at the fastest query–key rate would narrowly meet the 8K goal
by 2.16 ms with no other work. Using the best observed median **for each
class of operation** instead gives a 148.52 ms shortfall. This sensitivity
uses the [AC-02 original means](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json)
at each length. It predicts neither hardware limits nor measured prompt time.

| Fresh IDs | Original → current, s | 30% goal, s | 60% goal, s | One fastest rate, s | Four class rates, s |
|---|---:|---:|---:|---:|---:|
| 8,192 | 10.320 → 8.255 | 7.224 | 4.128 | 7.222 | 7.373 |
| 32,704 | 54.256 → 45.091 | 37.979 | 21.702 | 38.557 | 39.275 |

The [previous backend decision](../../docs/prefill/project-profile/backend-decision.md)
applied the fastest long-chain rate to every operation under older targets.
[ProjectAmdahl](../ProjectAmdahl/README.md) transfers measured stage shares
and keeps other costs fixed. This calculation assigns zero cost to all
other work and gives each class its own fastest observed median from
three separate synthetic tests. No measured build ran this combination.

## Cumulative cost

For n input IDs let m = n−1. Count the 39 complete multirow layers.
Count two useful operations per multiply-add, with no padding credit.

* For the six K=5,120 projections, use
  `2 × 39 × m × 5120 × (2 × 5120 + 2 × 1024 + 2 × 17408)`.
* For down use `2 × 39 × m × 17408 × 5120`.
* Each of QK and PV uses `2 × 39 × 40 × 128 × m × (m+1)/2`.
  The causal triangle includes all previous chunks and the diagonal.

| Operation | Selected method | Useful TOP/s | 8K seconds | 32K seconds |
|---|---|---:|---:|---:|
| Six projections | square-01 square | 32.548 | 4.734 | 18.901 |
| Down | square-01 square | 31.371 | 1.815 | 7.247 |
| Query × key | hot-01 persistent | 32.930 | 0.407 | 6.485 |
| Probability × value | hot-01 helper | 32.158 | 0.417 | 6.641 |

For each method, divide useful operations per dispatch by the median
of its eight recorded GPU durations. Keep the largest rate per class.
Divide each prompt count by that class's rate and sum the four times.
This charges serial use of the same arithmetic resource and gives no
credit for hypothetical concurrent compute engines. The [report](report.json)
keeps the selected shader identities and per-class costs. Positive excess
is time above the goal. All calculations use exact fractions until display.

The inputs repeat small panels. The attention proxies chain K=4,096
instead of running repeated K=128 and K=32 reductions with online softmax.
No extra time is charged for real weight unpacking, causal masks, padding,
softmax, activation, normalization, cache traffic, the cache-only layer,
final token, launch or synchronization. A proxy command's own loads and
stores remain in its GPU duration. Selecting winners across separate runs
favors this hypothetical combination. The analysis cannot establish peak
throughput, certify an unseen implementation or exclude a different
algorithm. The [word-01](../../docs/prefill/project-cycle2/evidence/word-01/verified.json)
real-weight times use a synchronized host clock for a block already
containing these products. Adding that result would double-count work.

## Offline replay

[rates.py](rates.py) pins seven files. These are the registered plans and
raw trial rows from [hot-01](../../docs/prefill/project-cycle/evidence/hot-01/records),
[collective-01](../../docs/prefill/project-cycle/evidence/collective-01/records)
and [square-01](../../docs/prefill/project-cycle/evidence/square-01/records),
plus the verified AC-02 report. It checks shader identity, geometry,
arm order and coverage. The parent studies own numerical validation
and the AC power, prediction and cache checks. No private build or model
files are required.

~~~sh
R=Research/ProjectArithmeticRates
python3 -I -B -S "$R/test_rates.py"
python3 -I -B -S "$R/rates.py" | cmp - "$R/report.json"
~~~
