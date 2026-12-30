# Chat pickup and the second callback at 8K

**During reading, cutting queue wait alone leaves seven scheduled first-text misses. The 100-pair gate allows five.** During generation the same calculation leaves two. A second delay occurs after the first callback. Measure it separately from first text.

We replayed the [reading](../../Review/docs/prefill/project-cycle2/evidence/w-prompt-8192-01/verified.json) and [generation](../../Review/docs/prefill/project-cycle2/evidence/w-generation-8192-01/verified.json) panels on the M5 Pro. Each contains 100 alternating-order pairs of direct and loaded service, with 300 correct loaded tasks on repeated inputs. These are warm interruption workloads with private chat. They cannot measure a fresh 8K document or establish a gain in model accuracy.

## How much delay can the sender and queue consume?

| Phase | Measured scheduled p95 | 1.10× idle limit | Remove queue only | Remove sender and queue | Largest modeled joint cap |
|---|---:|---:|---:|---:|---:|
| Reading | 235.098 ms | 201.855 ms | 206.649 ms | 198.887 ms | 2.967457 ms |
| Generation | 217.016 ms | 199.996 ms | 179.741 ms | 179.729 ms | 20.267533 ms |

The last three columns are counterfactuals. Keep each request's measured time from service start to visible text fixed. Clip the preceding wait from its scheduled arrival to service start to a common limit. Preserve faster arrivals. Recompute nearest-rank p95 on all 100 requests. Among measured misses, the sixth smallest allowance left after service is the largest passing cap. Both panels have five misses at that cap and six at one nanosecond above it. Applying either limit would shorten all 100 arrivals in that panel. This calculation gives a design budget under fixed service, not a guarantee that such pickup is possible.

## What happens after first text?

We applied the [earlier 32K analysis](../ChatBudget/README.md) unchanged to the gap between callbacks one and two. The 80 ms criterion and time bins came from exploratory analysis. These repeated 8K observations provide a cross-check on known workloads.

| Loaded chat during reading | Gaps over 80 ms | Observations |
|---|---:|---:|
| First callback under 1.10 s after the preload's last decision | 1 | 57 |
| 1.10 s to under 1.20 s | 0 | 8 |
| At least 1.20 s | 34 | 35 |

Reading had 35 long gaps, split 19 and 16 across the two trial orders, versus one idle. Generation had one in each condition. Intervening agent decoding prevents the preload interval from representing inactivity during generation. The audit excludes that breakdown there. Elapsed time alone cannot identify the cause.

Reading's p95 to stop was 505.546 ms. Substituting each corresponding idle gap yields 424.548 ms, still above the diagnostic 423.494 ms threshold. Also removing queue wait yields 394.446 ms. These substitutions cannot improve first text.

**Decision.** Keep the current scheduler. Measure dispatch, service start, the first two callbacks, native submission and completion together. Require the matched idle comparison, both arrival clocks, exact answers, cancellation and background progress. Do not add a periodic wakeup or a residency policy based on this association.

## Reproduce

Run from this directory with Python 3.11 or later. All inputs are local. No model or device is required.

~~~sh
python3 -I -B -S test_arrival.py
python3 -I -B -S audit.py | shasum -a 256
~~~

The expected output digest including the final newline is `fda49901779ed9b2b7d9e4f886ab265b3894bfb4f06f7f8291e21b81bd00314e`. Tests include an independent sweep of 100 synthetic panels, ties, exact thresholds and impossible limits.
