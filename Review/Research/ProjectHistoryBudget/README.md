# What the long attention kernel actually reads

**Recommend one isolated 32K screen for sharing dense K/V between adjacent query blocks.** Do not change the engine. Deleting every conversion would save at most 0.61% in the 32K time model. The larger opportunity is inside the 15.98 seconds of attention after the first chunk. Whether repeated operand loads cost enough time to justify synchronization is unknown.

## Replay

From the review root with Python 3.10 or later, use

```sh
D=Research/ProjectHistoryBudget
python3 -I -B -S "$D/test_history.py"
python3 -I -B -S "$D/history.py" | cmp - "$D/report.json"
```

An optional `--repo PATH` selects the source and evidence root. The [30 pinned inputs](inputs.json) include the [block accounting code](../ProjectBlockBudget/budget.py), two clean/profile pairs, the registered control identities, source generators, a repeated-operand helper and two prior attention trials. No models or builds are needed. The original generated Metal header and staged prompt readers were inspected by hash. Offline checks verify their registered identities, the available source and the generator anchors. The [report](report.json) contains counts and scenarios. Existing trial verifiers cover the full protocol.

## Observed time

One fresh dictionary pair per length on an M5 Pro using AC power. Both clean/profile pairs match all 64 predictions at zero prompt reuse. The table covers layers 0–38. Timed history commands include both historical and current rows. Chunk zero runs native attention without history and stays outside every proposed saving.

| Quantity | 8,192 | 32,704 |
| --- | ---: | ---: |
| Clean / instrumented time to first ID, seconds | 8.395 / 8.647 | 46.975 / 44.965 |
| History calls | 117 | 585 |
| Conversion command union, seconds | 0.05775 | 0.27219 |
| Attention command union, seconds | 1.04080 | 15.98107 |
| Combined union / excluding other-command overlap, seconds | 1.09855 / 1.06911 | 16.25326 / 15.90457 |
| Host submissions for both, seconds | 0.02518 | 0.04136 |
| Conditional gain if all conversion disappears | 0.668% | 0.605% |
| Conditional TTFT floor deleting both stages, seconds | 7.328 | 29.995 |

All ceilings scale selected command intervals by clean time divided by profile time, holding the remainder fixed. GPU and host clocks have independent origins. Time opening a command can include waiting on other work in a six-command queue. No hardware byte counters or per-dispatch samples were available. The first chunk, final layer, last prompt token and cache writes stay charged. The sizes recorded by the cache-write probe include retained state and cannot serve as bytes transferred.

## Where repetition occurs

The persistent cache uses affine4 in groups of 64. For one layer and token, K plus V occupy 1,152 packed bytes or 4,096 BF16 bytes across eight KV heads. Historical rows come from the packed cache. The current chunk uses its original BF16 K/V for attention, even though those rows are also appended to the packed cache once for future chunks.

* At 8K, the staged MLX adapter dequantizes the active view, then replaces the current slice with original BF16. Count 479,232 historical layer-rows and 239,577 current rows across all nonempty histories. The report shows the extra logical decode before replacement. Compiler fusion and internal MLX SDPA loads are unknown.
* At 32K, the converter reads 9,565,920 historical layer-rows across 15 calls per layer, eight times the number of distinct previous rows. Their packed payload totals 11.02 GB. Each 16-channel lane accesses a scale and bias shared among four such segments. Counting those repeated references gives 14.69 GB. The converter copies 1,195,701 current rows directly and produces 44.08 GB of dense pairs cumulatively. The largest pair occupies 133,951,488 bytes.
* **The 32K query loop reloads expanded BF16.** Each previous layer-row is addressed by 32 query blocks, five query heads per KV head and four SIMD groups per block. This gives 640 source references per expanded historical element within a call. The resulting historical and current K/V load counts correspond to 25.076 TB and 1.641 TB. These decimal volumes aggregate addresses over the prompt. Caches, coalescing, compiler transformations and actual DRAM traffic are unobserved.

The 64-query × 32-key resident kernel visits 407,693,520 tiles. Of those, 382,287,360 lie completely before the live boundary. A further 698,880 straddle it. Only 2,193,360 use the causal edge loop. The extra masked or padded score positions are 0.48% of the 834,956,328,960 matrix positions. QK and PV require 425.45 trillion useful multiply/add operations and 427.50 trillion including shape padding. This excludes softmax, rescaling, memory and conversion. There are 26.09 billion logical row softmax updates. The probe cannot isolate their durations.

## One falsification test

Retain the converter, query registers, BF16 inputs and current mask. Combine query blocks `2i` and `2i+1` of one head in one 256-thread group. The eight SIMD groups each keep their existing 16 queries. For only the first `floor(start/32)` slabs, each thread copies 16 BF16 K values and 16 BF16 V values into a shared 16 KiB slab. Synchronize before consuming it and before overwriting it. Reuse the existing NAX threadgroup load template, the same ordered eight QK updates, running max and sum, and two PV updates per output pair. Leave compressed decoding entirely outside this loop.

For the remaining slabs use direct, length-guarded dense reads. Iterate uniformly to the larger of the original two limits. Each half masks against its own absolute query index and skips arithmetic and accesses beyond its own limit. Place shared barriers outside divergent control flow, including the midpoint of PV. The first mixed slab must preserve the exact historical/current split. Check group size and static scratch availability before dispatch and fall back to the original resident path on unsupported inputs. No extra append is allowed.

This removes 21.92 TB of modeled device load references, adds 3.13 TB of scratch stores and 25.05 TB of scratch loads and requires two explicit scratch barriers per cooperative copy. The model counts 382,287,360 such group barrier visits. It assumes no new spills or occupancy loss. It predicts no ratio of physical bytes or elapsed time.

The repeated-operand QK and PV helpers imply 13.14 seconds for the padded matrix shapes when every other cost is hidden. Depending on overlap attribution, that optimistic scenario saves 5.55–6.32% of clean prompt time. It establishes no hardware limit. A 3% whole-prompt gain would require 8.44–8.63% shorter attention, about half that idealized gap. The historical 30% goal requires 4.27× faster attention alone. The 60% goal is unreachable from this stage alone under the stated model.

**Stop after one synthetic comparison unless all conditions pass.** Use the existing 18-shape MLX oracle and eight reversed pairs per shape with synchronized completion, identical converter inputs and one warmup per method. Require exact finite BF16 K/V and outputs, unchanged fallback on three short cases, zero swap-outs and at least 10% lower sum of medians across the 15 long shapes including conversion. The earlier panel layout saved 2.27% on that isolated metric and won 119 of 120 pairs, yet won only one real document. Lookahead lost all 120 pairs. A successful new screen would still need at least 3% lower clean TTFT on each of dictionary and logbook in reversed orders, exact predictions and active KV, a verified fallback and a sampled peak below 12 GiB. Otherwise retain the existing reader.
