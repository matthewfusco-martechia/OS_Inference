# Can prompt rows share part of an ordered projection?

**Do not schedule a kernel.** The archived activation census rules out whole-row sharing beyond the first QKV projections on these two documents. A shorter shared prefix of input **channels** could remove arithmetic even when rows differ. The available counts cannot establish a single such match. This is a test of reuse inside one projection in one prompt chunk. It says nothing about matching saved documents or intersections between chunks.

## What the records prove

[count-01](../../docs/prefill/project-cycle2/evidence/count-01/verified.json) sampled eight unsigned BF16 words at each QKV, output, gate/up and down input across 39 complete layers. Only layer zero QKV admitted any possible duplicates. Charging each potential 64-row tile removal to its own earlier command reproduces optimistic limits of **0.2514%** at 8,192 and **0.2182%** at 32,704. Equal sampled tags cannot certify full equality. The later 620 and 2,480 sites each had one distinct tag per live row. That also rules out repeating an entire sequence of such rows within a site. Matching token text alone cannot establish equality after attention.

The [sampler](../ProjectActivationCounts/ActivationCounts.swift.in) used columns `1+j×(K/8)` for j from 0 through 7. The final sample lies at 4,481 for K=5,120 and 15,233 for K=17,408. Any exact K16-aligned prefix longer than **4,480 or 15,232** contains every sample. Thus it cannot repeat at these sites. The proof preserves the original ordered channels. A different order, approximate equivalence, equal quantized codes or a repeated interior subsequence gives no such authorization.

## A different arithmetic shortcut

Use a 64-row projection block with four 16-row SIMD groups. Require 16 disjoint sets of four rows, each set equal in **every BF16 word** of the first 7K/8 channels. Give corresponding rows the same lane position in each group. One group computes the initial K16 updates. All four groups must still perform their ordinary shared weight loads and reach the original barriers. Relay the leader’s 16×64 FP32 accumulator words through a separate 4 KiB threadgroup buffer, then let each group process its own remaining K/8 columns. Preserve the initial +0, the exact update order and all BF16 casts. Scatter once to original positions before any dependent operation. Incomplete blocks or unmatched inputs use stock.

The [packed](../../scripts/first_read/M5Packed.swift) and [fused](../../scripts/first_read/M5UnifiedFusion.swift) operators already use 18 KiB of shared BF16 scratch. The proposed relay would bring the explicit total to 22 KiB. In the long fused path it copies the separate 32 gate and 32 up FP32 columns before any activation. No term moves past another term. The premise is that the same NAX instruction at the same lane coordinates with identical inputs and accumulator words is deterministic across SIMD groups. This needs physical verification before reliance.

The CPU fixture runs both K extents and compares 64 projected FP32 outputs per extent using legal affine4 coefficients with at most one nonzero contribution per K16 step. Copying the FP32 state passes. Rounding it first to BF16 changes a cancellation result from `3b00` to `0000`. This sparse fixture avoids assumptions about the device’s internal reduction tree. It cannot certify the native kernel.

Two synthetic populations demonstrate the missing information at every live width. For row i, set the last sampled word to `0x3800+i`, channel 2 to `0x3f80`, and channel 7K/8+2 to `0x3000+i`. Other words are positive zero. The second population swaps the two unsampled channels. Each row retains the same eight sampled words and the same full multiset of values. Every prefix in the first population matches, while every prefix in the second is unique. These are BF16 counterexamples to inferring eligibility from the recorded statistic. They make no claim about which activations occur in the model.

## Required coverage

Each eligible block removes `3/4 × 7/8 = 65.625%` of its multiply-adds. Give it the same fraction of that block’s duration, including weight loading and any fused activation. Assume free grouping, checks, scratch, scatter and fallback. The selected commands have no mutual overlap. Credit their whole duration even when other work overlaps. Use the earlier dictionary GPU durations divided by instrumented TTFT, transferred to the [AC-02](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) current mean. Retain first-layer QKV, all other work, padding and the final input on the ordinary path. The diagnostic dictionaries scored 8/8 and 0/8. Their instrumented elapsed times do not enter the model.

| Input | Current s | Best modeled cut if all full blocks qualify | Full blocks | Minimum for 3% below current | For 30% below original | For 60% below original |
|---|---:|---:|---:|---:|---:|---:|
| 8,192 | 8.255 | 4.389 s | 19,685 | 490 | 2,080 | 15,867 |
| 32,704 | 45.091 | 17.577 s | 76,880 | 2,648 | 14,246 | Impossible |

One block covers 64 input rows and **all** output columns at one site. The minima spend the most expensive blocks first. For 30% the design needs 23.47% and 40.46% of the maximum time credit. Charging just 5% of selected interval time to overhead raises the minimum counts to 2,781 and 17,161 and puts 60% out of reach at both lengths. A full input-prefix scan alone references 18.25 / 72.84 GB. The all-eligible FP32 relay adds 65.99 / 257.71 GB of local writes and reads. These are logical volumes. Physical traffic, branch cost and real speed are unknown. Keeping all weight loaders active could leave very little gain.

## Falsify before implementation

Only if an authorized activation audit is already necessary, count equal tuples of unsigned words from **channels 1–8** at each selected site. They are inside any 64-aligned nonempty prefix. For tuple frequencies f, report only `sum(f // 4)` per site. Equal full prefixes imply equal tuples, so dividing this sum by 16 and rounding down bounds the number of complete blocks. One eight-word pass reads 20.31 / 81.10 MB logically. Retain no tuples or activations. A sample may overstate eligibility.

The CPU helper `upper(rows, observed)` takes the selected trace rows from `census` and an aligned list of `[chunk, layer, site, m, quartet_count]`. Divide its result by the returned profile nanoseconds. Stop below 3% even with zero overhead. Above that, require a full word census and charged packing, synchronization and guard cost before a kernel request. A later validation would need matching FP32 traces, every forced ID and active KV byte, unchanged scores including failures, safe fallback before mutation, memory and power checks, and a paired end-to-end gain in both orders. Data-dependent grouping also requires a separate privacy review.

## Offline checks

The Python standard-library checker pins the public inputs and source files listed in [prefix.py](prefix.py). The [report](report.json) contains no prompt, token streams or vectors. No private checkout, model, compiler or GPU is needed.

~~~sh
D=Research/ProjectFreshStrategy
python3 -I -B -S "$D/test_prefix.py" -v
python3 -I -B -S "$D/prefix.py" | cmp - "$D/report.json"
~~~
