# Can a different affine4 loader save 3% of both fresh waits?

**No hardware trial recommended.** Selecting the fastest observed control time for each matching layer, operation and width would save only 1.39% at 8K and 2.01% at 32K. These are sensitivity calculations on measured distributions. A new implementation could exceed the recorded rates. The evidence supplies no chip throughput limit.

Run from the research root with Python 3.11+ and the standard library.

~~~sh
D=Research/ProjectGateWork
python3 -I -B -S "$D/test_gate.py" -v
python3 -I -B -S "$D/gate.py" | cmp - "$D/report.json"
~~~

The checker reads the pinned [profile helper](../ProjectSpeedFrontier/frontier.py), its AC-02 verified summary, both tail verified summaries and dictionary GPU traces, and the [second-cycle evidence](../../docs/prefill/project-cycle2/evidence) for rolling-01, operand-01, locality-01 (samples.jsonl and verified.json), word-01 and half-01 (verified.json). No weights or private files are used. The output is permanently ineligible for dispatch.

## Measured controls and conditional requirements

| Input IDs | 8,192 | 32,704 |
|---|---:|---:|
| AC-02 mean first ID, original → current, s | 10.320 → 8.255 | 54.256 → 45.091 |
| Additional 3% of current, s | 0.248 | 1.353 |
| Separate instrumented dictionary profile, s | 8.647 | 44.965 |
| Exclusive gate/up + down commands in that profile, s | 5.656 | 21.823 |
| Needed reduction on those commands alone | 4.586% | 6.181% |
| Needed reduction when including separate short activation | 4.483% | 6.181% |
| Reprice every command at fastest in its role, any layer or width | 4.797% | 2.227% |
| Match width too | 3.665% | 2.151% |
| Match width and layer | 1.391% | 2.006% |

The last three rows credit *every* ns saved, even during overlap. A layer has just one tail sample, so the strict match leaves that tail unchanged. The JSON also discounts deltas by each command's individually exclusive fraction. It prices the 3% target as 3% of instrumented wall time and transfers that fraction to AC-02. Command duration includes stalls. No independent unpack clock, counter traffic or critical-path compression was measured. Layer 39, the held final ID, all gaps, cache conversion and all other work keep their original charge.

The 156 / 624 gate/up and down commands per role reached aggregate useful rates around 29.8 / 30.5 TOP/s. The single fastest useful down commands reached 32.177 / 32.217. The repeated-operand BF16 down proxy in [half-01](../../docs/prefill/project-cycle2/evidence/half-01/verified.json) measured 31.370. A projection that treats this proxy as a hard ceiling would contradict a recorded command. Conversion-inclusive half lost every comparison.

### Independent real-checkpoint test

The three later control panels use matching checkpoint weight, input and reference hashes for layers 0, 19, 38 and synthetic activations. Their clocks include graph construction, activation, down and synchronization. For each case discard only the registered warmup pair and replay AB BA BA AB, computing four-sample medians and both order-specific means. Weight full and tail widths 3:1 or 15:1 and average the three layers. Count 6 × (n−1) × 5,120 × 17,408 useful operations for one layer. All three panels reproduce the archived FFN totals and both orders.

| Pooled across orders | 8K | 32K |
|---|---:|---:|
| Observed stock range, useful TOP/s | 30.72–30.95 | 30.76–31.42 |
| Needed under proportional FFN pricing | 32.16–32.41 | 32.78–33.49 |
| Largest savings mixing the fastest same-case stock medians | 0.764% | 2.115% |
| Locality variant, AB / BA block saving | +2.95 / −1.28% | +3.32 / −0.76% |

Even the best same-case mixture is unavailable to a real dispatcher. Stock measurements from different runs can differ for reasons unrelated to source. Under a no-growth policy any packing must include construction, retention, fallback and all scratch in the live footprint. A tied MLX allocation delta alone cannot establish this.

The earlier all-FFN comparisons in mtx-02 (expanded full K), pal-01 (reused 16-entry palette), prod-01 (dedicated producers) and word-01 (packed extraction) saved approximately −70/−72%, −69/−62%, −16/−11% and +2.53/+2.71% respectively. Different controls matter. Even the faster word candidate reached only 28.76/29.42 useful TOP/s under its own harness. The [earlier dense audit](../../docs/prefill/low-precision/README.md) missed 12/78 cases. The dual-01 overlap sensitivity changed sign across lengths, count-01 found ≤0.252% available from exact repeated rows, and [FFNSkip](../ProjectFFNSkip/README.md) rules out generic small-term pruning. Rolling activation loads, reordered weights, wider operands and these concurrency attempts supply no basis for repeating the loader sweep.

## Two falsifiable decisions

1. **Joint gate.** A simultaneous 4% reduction on gate/up + down and 4% on exclusive attention projects to 3.136/3.332% of current waits. At 8K this counts every stage-4 command. At 32K it counts only the 15 chunks with history. No converter credit or overlap is claimed. If the old word gain transferred intact, a partner would still need 10.08/4.85% off attention at pooled medians and **17.64/4.99%** in the weaker order. Require both orders on the actual same compiled control, including conversion, all shapes, lifetime and synchronization. A long-only attention improvement cannot meet this joint test. No justification for stacking unrelated microbenchmark gains.
2. **Reject before attempting a terminal skip.** A possible way to remove matrix updates is to exit after 75% of K only when every output on the tile provably rounds to the same stored BF16 word. This differs from testing an isolated middle term, since no later cancellation remains outside the bound. Always keep K16 order and all barriers through that K64 boundary. The separate gate and up tiles are 64×64, or paired 64×32 each for [fused 32K](../../scripts/first_read/m5_unified_fusion_source.py). Both halves must qualify together. The omitted suffix would be 1,280 or 4,352 products per output. A quarter of matrix time credited per skipped panel requires time-weighted coverage of at least **18.34/24.73%** across gate, up and down, or **55.20/74.48%** for down alone. A checking tax of 1% of covered-stage time adds four percentage points. This optimistic linear model credits even fixed costs proportionally and counts partial tiles.

### Why the second idea stops on CPU

For a conditional BF16-only proof, let p be one normal FP32 partial. Let d be the distance to the nearer rounding-cell midpoint of its BF16 result. Let A,W bound all remaining activation and decoded weight magnitudes on the tile. With q suffix terms, normal or exact-zero intermediates and products, no overflow, exact BF16 products and a binary32 nearest-even addition tree with at most q rounded additions per path, the deviation is bounded by

~~~text
q A W + γ (|p| + q A W),    γ = q / (2^24 − q).
~~~

Each leaf's scaling error is bounded by γ. Sum magnitudes without assuming cancellation. Require strict inequality below d for **every** valid word, rejecting zeros, ties, specials, edges and unavailable arithmetic guarantees. The [CPU checker](suffix.py) gives only a veto. One sampled absolute product at or above the tolerance suffices to reject this uniform certificate. A surviving witness cannot authorize a skip. At p = 1 and q = 4,352 the product bound must be below 3.891 × 10⁻⁷. Even with the optimistic zero magnitude bound, 835,798 of the 8,388,608 FP32 values in [1,2) fail this certificate. This is exact enumeration of possible words via intervals, with no distribution or independence assumption. The asymmetric gap matters. Subtracting 3/1024 at 1 crosses the lower midpoint despite being less than half the upward spacing.

**The existing FP32 comparison also matters.** With the smallest q here, γ already exceeds the relative distance to a nearest FP32 midpoint. The same general perturbation bound certifies no nonzero normal FP32 word at FP32 precision. A tested suffix can leave the BF16 result unchanged and alter FP32. Moreover [ordinary addition models](../ProjectVectorOrder/README.md) missed actual NAX digests. There is no validated instruction contract supporting even the weaker proof. Preserve all existing numerical guards and the full computation.

Reopen only with an exact, hardware-supported carry certificate. The first possible falsifier would then count vetoes on one partial and one remaining coefficient pair per tile inside an already authorized diagnostic, retaining only aggregate counts. Stop if even the optimistic surviving time fraction misses either floor. Charge any real guard, full scalar coverage, metadata, spills and missed overlap before considering an isolated operator trial. Require identical FP32 and BF16 checks, no new peak memory, exact 64 IDs and complete active cache, unchanged scoring including wrong replies, both launch orders and matched whole waits before drawing service conclusions. No new device job follows from this check.
