# Preparing the next gate and up weights on the CPU

**Keep both packed readers. Do not schedule this producer.** Giving the
CPU all its preparation time for free and the GPU the fastest observed
K=5,120 hot rate estimates only 1.84% / 2.12% off current first-ID waits
at 8K / 32K. This is a sensitivity to observed rates. It cannot establish a
hardware ceiling or an actual CPU or GPU speed.

## What was tested offline

Use a single CPU writer, one or two private 340 MiB buffers and the original
GPU reduction owner. No output columns move to the CPU. Immutable weights
are available early, independently of prompt state. The CPU can expand
gate and up for layer j+1 while the GPU is still using layer j. Keep the
original chunk-major schedule, all attention and cache operations, final
layer and held prompt ID. Leave down packed. The earlier generic dense
down path changed BF16 words on all 12 cases.

* Read each pair of 17,408 × 5,120 affine4 group-64 matrices once per
  layer and chunk. Follow the [loader](../../scripts/first_read/m5_packed_source.py#L23)
  high-nibble mask, scaled FP32 multiplication, bias and BF16 rounding.
  The [CPU fixture](pipeline.py) checks two 64-term blocks by reconstructing
  all 8,192 BF16 words independently from integer numerators. A different
  float mode, negative zero, exceptional coefficient or rounding convention
  still needs full comparison on the actual platform.
* The hypothetical GPU loader reads the dense BF16 operand into the same
  staged K64 panels. Keep all 16×32×16 updates in ascending K order with
  original FP32 carry. At 8K keep standalone activation. At 32K place 32
  gate rows then 32 corresponding up rows and keep the
  [original casts and exponential](../../scripts/first_read/m5_unified_fusion_source.py#L40).
  The public dense timings do not demonstrate this exact implementation.
* The CPU cannot reuse slot i until its previous GPU consumer finishes.
  Signal readiness only after all CPU writes and publish no mutable MLX
  aliases. Synchronize the GPU read and fence actual completion before
  recycling. Account for command submission, startup, preparation, stalls,
  cancellation and drain. No work starts before the user clock. Only
  untouched requests may fall back to the original path. After mutation,
  discard on failure and never rerun that cache.

This differs from [CPU column ownership](../ProjectColumnSplit/README.md),
[GPU expansion plus a changed full-K operator](../ProjectDeviceMatrix/evidence/mtx-02/README.md)
and [overlapping adjacent chunks](../ProjectOverlapCeiling/README.md).

## The consumer fails first

| G64 prepared input | 8,192 | 32,704 |
|---|---:|---:|
| AC-02 original / current first ID, seconds | 10.320 / 8.255 | 54.256 / 45.091 |
| Exclusive gate/up seconds transferred to current | 3.605 | 14.619 |
| Gate/up consumers, including tails | 156 | 624 |
| Earlier preexpanded GPU pair, weight expansion excluded, ms | 23.251 | 23.304 |
| Later packed short / fused long control, ms | 23.230 | 23.235 |
| Most favorable pair duration to save 3% of current, ms | 21.821 | 21.783 |
| Most favorable pair duration for 30% off original, ms | 16.772 | 12.325 |
| Padded TOP/s needed for 30%, favorable to exclusive | 43.53–44.23 | 59.24–60.70 |
| Shortfall to 60% even deleting all exposed gate/up, seconds | 0.521 | 8.770 |

The operator rows are **different sessions** with synchronized host clocks.
The [dense study](../../scripts/first_read/M5Products.swift#L74) uses
gate and up at layers 0, 19 and 38 with the same normal BF16 seed and
shape as the [packed study](../../scripts/first_read/M5PackedBench.swift#L102)
and [fused study](../../scripts/first_read/M5UnifiedFusionBench.swift#L19).
The last two record matching weight hashes. The first lacks those hashes.
Use medians over balanced orders, sum gate and up, average the three
layers and weight full/short chunks 3:1 or 15:1. The long fused control
includes activation. The candidate proxy receives that activation free.
The shorter control and proxy both omit their standalone activation.

A second comparison rescales each early preexpanded time by the ratio
of later to earlier quantizedMM times at the same layer, role and width.
Repeating with the transient dense operation as common reference gives
another sensitivity. Neither comparison favors preexpansion. Across all
three estimates the dense pair is 0.09–0.32% / 0.25–0.47% slower. This
small difference cannot be interpreted as a measured regression.
The favorable conclusion is that a faster *consumer* is needed even
before preparing and moving data.

## Timing and resource constraints

[Rebuild](pipeline.py) the exclusive stage-7 intervals using the
[pinned public dictionary traces](../ProjectSpeedFrontier/frontier.py).
Each stage-7 command follows its predecessor. Preserve unrelated gaps
and any interval occupied by another stage, including five entirely
covered long commands. Scale each original clock by current AC mean
over profiled duration. First-ID means retain wrong answers. No
correction for unobserved dispatch internals or changes in background
load is possible.

The CPU starts the next decode at the later of its previous finish
and the previous slot release. The GPU starts consumption at the later
of its original dependency point and CPU readiness, plus any charged join.
If h ns of the old consumer overlap another stage and the new consumer
takes q ns, charge max(h,q) in the favorable case, or h+q in the exclusive
case. The former assumes movable overlap within the command. These are
fixed-work schedule sensitivities. The 32.548 TOP/s hot input comes from
[a repeated synthetic panel](../ProjectArithmeticRates/README.md).
New consumer work is priced at 2,048 padded rows. No hypothetical
CPU co-execution rate is treated as measured.

* CPU read plus write totals **71.26 / 285.03 GB**. If each 64-row GPU
  tile loads every operand once, logical weight reads grow from
  0.50 / 2.00 TB packed to 1.78 / 7.12 TB dense. Caches, bandwidth sharing
  and eviction make actual DRAM traffic unknown.
* The first consumer alone needs 456,785,920 bytes ready after roughly
  20.08 / 20.64 ms. Under the favorable 3% consumer schedule the no-stall
  CPU threshold is 22.75 / 22.14 logical GB/s with one or two slots.
  At 10 GB/s and a 50 µs join the second slot reduces estimated stalls
  from 2.639 / 3.609 s to 55 / 65 ms. The faster hypothetical consumers
  then save only 2.23% / 2.79%. The first-fill and tail costs stay charged.
* Adding two buffers to the largest observed AC process samples leaves
  about 1.81 / 0.39 GiB below 12 GiB. This is no allocation proof. A
  trustworthy bound would also include original weights, GPU backing,
  allocator slack, synchronization, driver costs and protected reserves.

Moving nonmatrix work or pipeline creation into gaps has weaker evidence.
Even removing all exclusively auxiliary commands **and every uncovered
nanosecond** in these traces with the matrix timeline fixed yields only
5.00% / 2.86%. This is not additive to repricing stage 7. The traces lack
compiler-specific attribution. Stalls inside a command, process setup
and [the separate follow-up compile question](../ProjectFollowUpSubmission/README.md)
cannot supply fresh first-ID credit.

Reopen this path only with evidence of a faster GPU consumer. First require
actual matched controls against the exact consumer, all CPU prep and joins
charged, both orders favorable, all FP32 prefixes and BF16 results equal,
and the 3% thresholds above met. The 30% objective needs the stricter
durations and the 60% objective requires more than this stage. Any real
benefit then requires matched whole requests, all 64 predictions and
active state, original quality scoring and complete memory and swap checks.
No trial, launch, device, memory or release authority is provided.

~~~sh
D=Research/ProjectFreshPipeline
python3 -I -B -S "$D/test_pipeline.py" -v
python3 -I -B -S "$D/pipeline.py" | cmp - "$D/report.json"
~~~

[report.json](report.json) contains the exact input hashes. The replay
requires only these public files and Python 3.10+.
