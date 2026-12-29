# Can exact zero softmax weights retire whole PV updates?

**Keep the existing first-read routes.** The schedules alone expose too little removable work. No archived measurement shows a large population of *fully zero* online probability fragments. A cheap, one-sided count would address that uncertainty before any kernel or timing trial.

## Reproduce offline

Run from the research root with Python 3 and its standard library.

    python3 -I -B -S Research/ProjectFreshWork/test_pv.py
    python3 -I -B -S Research/ProjectFreshWork/pv.py
    python3 -I -B -S Research/ProjectFreshWork/pv.py --upper 32704 532368136

The last command prices a hypothetical count one below the 3% break-even point. It neither reads a model nor observes coverage. [pv.py](pv.py) pins ten existing inputs, including the two earlier dictionary GPU command traces, their matched clean/profile checks, the [AC-02 comparison](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json), [helper rates](../ProjectArithmeticRates/report.json), [route hashes and tile counts](../ProjectHistoryBudget/report.json), and three source files. No SDK, local generated shader or private data is required. The tests enumerate the mask and a small optimal-placement problem independently, reject changed shapes and targets, and check exact binary words.

## What would be removed

The [resident generator](../../scripts/first_read/m5_attention_next_source.py#L35) and [unmasked-loop split](../../scripts/first_read/m5_core_stage.py) control the long route. The recorded M5AttentionNextSource.swift hash begins 7f15d58f. Within a 64-query group, four SIMD groups handle 16 rows each. For each 32-key slab a group computes QK, scales, updates the online maximum, exponentiates, updates the denominator and rescales the numerator. Each of its two 16×16 FP32 probability fragments then drives four ordered 16×32×16 updates against BF16 V. The proposed test is **after** ExpSubOp and **before** each matching PV update. It is independent of the [earlier scalar rescale idea](../ProjectAttentionBudget/README.md).

* Only an all-zero 256-word fragment can qualify here. The full visible slab must be past slab zero, with a complete query tile and no mixed history/live slab. Preserve QK, maximum and sum, rescaling, all remaining K16 updates, order, masks, all barriers including the midpoint barrier, conversion and every cache byte.
* Even if every word has zero magnitude, reject nonfinite V and unsafe destination words. Check each 16×32 destination at its actual update point, including the second K16 after the first. The CPU condition admits normal FP32 or +0 accumulators only. Under round-to-nearest adding +0 to −0 produces +0, so bypassing can change a sign. Zero times infinity also invalidates this shortcut. Device arithmetic would require independent exact checks. Avoiding the V load needs a separate finite-value guarantee.
* An unchanged denominator is insufficient. Give the prior slab denominator 1 and numerator 0. Add sixteen exact weights 2⁻⁶⁴ per row with a single corresponding V of 1 and the rest zero. A binary32 denominator still rounds to 1. The resulting BF16 word is 1f80 instead of 0000 after elision. This post-exponential fixture establishes a numerical hazard, without assuming particular model values or Metal underflow behavior. Final normalized weights and small-logit thresholds cannot stand in for the actual FP32 words.

## Conditional cost decision

AC-02 is the group-64, zero-reuse comparison. The 8K m5extended control calls MLX attention. Its counts below model a port of the resident geometry over all four chunks. Port cost and parity are unresolved. For 32K the actual m5attnl resident path runs chunks 1–15. Chunk zero stays unchanged. Both profiles stop at the first 39 layers of bulk work, leaving the final layer, final token and other costs charged.

| Quantity | 8,192 | 32,704 |
| --- | ---: | ---: |
| Original / current AC-02 mean first prediction, s | 10.320 / 8.255 | 54.256 / 45.091 |
| Gap to 30% / 60% below original, s | 1.030 / 4.126 | 7.112 / 23.389 |
| Earlier profiled stage-4 commands | 156 | 585 |
| Exclusive / inclusive share transferred to current, s | 1.071 / 1.072 | 15.677 / 16.026 |
| Padded K16 score fragments | 206,069,760 | 3,261,548,160 |
| Fragments containing only masked positions | 1,198,080 | 6,071,520 |
| Separate optimistic masked-only credit, ms | 3.18 | 14.78 |
| Eligible unmasked fragments | 198,132,480 | 3,125,778,240 |
| If every eligible fragment skipped, half-credit case, s | 0.515 | 7.680 |
| Same eligible work at isolated PV helper rate, s | 0.404 | 6.370 |
| Minimum eligible fraction for 3% below current | 45.11% | 17.03% |
| Minimum eligible fraction for 30% below original | infeasible | 92.22% |
| Minimum eligible fraction for 60% below original | infeasible | infeasible |

Exclusivity subtracts the union of unrelated GPU intervals from the full union. The optimistic allocation uses the selected command union including overlap with other work. Selected commands do not overlap each other. Each command gets its elapsed time times current AC mean divided by the corresponding older instrumented dictionary wall time. Only in the sensitivity case is half of this credit assigned to PV, with equal price per padded fragment within a command. QK has equal matrix operation count. Softmax, stalls, load and overlap costs are unresolved. The solver spends the highest-priced eligible fragments first, assuming instant elision, no divergence and no checking cost. It uses no independence or prompt distribution assumption. A null minimum means the modeled target exceeds available credit.

The one-sided 3% counts are **89,384,964** and **532,368,137**. Charging just 1% of selected stage time to checks raises them to 93,491,162 and 596,651,598. The JSON also prices the extreme case assigning the *entire* stage to PV. The 32K repeated-operand helper case prices all eligible work below the 7.112 s gap. These are sensitivity calculations. Actual PV time, underflow prevalence, bandwidth, hardware ceilings and prompt savings were never measured here. Logical value loads can hit cache. Masked accounting is a separate orientation and excludes any credit for skipping QK.

## Smallest missing measurement

Only if a diagnostic pass is otherwise justified, sample one fixed FP32 word of each candidate fragment immediately after exponentiation. Count zero-magnitude samples in a local register over all slabs and write one UInt32 per SIMD group at completion. Retain only the aggregate count and checked denominator per length. A nonzero witness rules out that fragment. A zero witness proves nothing about the other 255 words. This takes 20,480 bytes of temporary count output per dispatch, reusable after consumption, and entails hundreds of millions to billions of tests. No per-slab atomics, raw scores, vectors or request timing are needed. Keep this confined to authorized synthetic work because data-dependent output and runtime need separate privacy review.

Use a complete original-control pass and require unchanged dispatch geometry, every forced ID, every active cache byte, quality outcomes including failures, memory and no-swap guards. A short-route port would first need its own unchanged MLX comparator. Reject the half-credit strategy below the counts above. If an upper count clears them, measure full all-zero coverage and each safety check before considering an isolated exact-output trial. An upper count alone cannot admit anything. Keep the prior 10% combined-stage test and paired whole-prompt tests in both orders including every check and synchronization. No route change, queue request or promotion follows from this report.
