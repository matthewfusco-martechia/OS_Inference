# What would an independent exact arithmetic path need to deliver?

**Decision — keep the current controls.** No tested second execution path
has demonstrated both the required arithmetic and independent throughput.
If a new primitive becomes available, test one feed-forward partition
first. A 2% slowdown on the existing GPU work would erase its 3% decision
margin at both lengths. No hardware run is recommended on this evidence.

## Reproduce offline

From the research root, run the following with Python 3.11+.

~~~sh
D=Research/ProjectSpeedFrontier
python3 -I -B -S "$D/test_frontier.py" -v
python3 -I -B -S "$D/frontier.py" | cmp - "$D/report.json"
~~~

[frontier.py](frontier.py) needs only the 13 public inputs listed under
`inputs` in [report.json](report.json). It checks each SHA-256 against its
own pins. No model, prompt, private build, SDK or device access is needed.
The parent studies own their collection and output checks.

## Measured work

The [AC-02 panel](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json)
has four zero-reuse observations per arm and length on the 48 GiB M5 Pro,
Qwen3-14B affine4, 4× YaRN, G64 cache. Mean time to the first prediction
fell from 10.320 to 8.255 s at 8K and 54.256 to 45.091 s at 32K. These
controls matched 1,024 timed predictions and four cache audits. The
panels still scored only 15 and 4 correct fields respectively.

The separate instrumented [8K](../../docs/prefill/project-cycle/evidence/tail-8192/verified.json)
and [32K](../../docs/prefill/project-cycle/evidence/tail-32704/verified.json)
dictionary trials give Metal command intervals. Each rate divides useful
operations by the **union** of device intervals for that role. Count two
operations per multiply-add, 39 bulk layers, n−1 rows and only the valid
causal triangle. The 32K gate/up command includes activation. The short
activation has its own command. Commands can contain unrelated work or
overlap. The trace cannot isolate matrix instructions or physical traffic.

| Command | 8K seconds | 8K useful TOP/s | 32K seconds | 32K useful TOP/s |
|---|---:|---:|---:|---:|
| Q, K, V projections | 0.799 | 29.35 | 3.129 | 29.92 |
| Causal attention | 1.123 | 23.87 | 16.066 | 26.58 |
| Output projection | 0.559 | 29.94 | 2.203 | 30.36 |
| Gate and up | 3.825 | 29.77 | 14.941 | 30.43 |
| Down | 1.909 | 29.83 | 7.431 | 30.59 |

Pricing all products at the fastest observed [per-class helper rates](../ProjectArithmeticRates/README.md)
and charging zero for everything else gives 7.373 and 39.275 s. Even
that misses the 30% goals of 7.224 and 37.979 s. Holding remaining work
fixed instead yields 7.785–7.881 and 40.563–41.492 s. These estimates
cannot establish silicon limits. The 60% goals are 4.128 and 21.702 s.

## Resource thresholds

Consider a second resource that owns whole outputs and never splits a
reduction. Divide Q/K/V into 16 matching 320/64/64-column strips, O and
down into 80 strips of 64, paired gate/up into 272 strips of 64 each, and
attention into eight sets of one KV head and five query heads. The latter
still compute every query and score, using the same causal history. Keep
the chunk seams, K16 order, BF16 affine decode, FP32 carries, activation
casts and final token unchanged. Use the intact G64 route for that length
as the control.

For each selected set of roles the replay partitions command intervals
at every endpoint. Inclusive accounting credits all selected intervals.
Exclusive accounting removes overlap with unselected commands. Divide a
credited interval equally among the active selected commands, then scale
by the ratio of current AC-02 mean to dictionary profiled time. All
remaining time stays fixed. The resulting two scenarios are sensitivities.
The trace does not establish the actual critical path.

For a role costing C seconds and W trillion useful operations, assign an
integer k of B strips to a second unit supplying R useful TOP/s. Charge
`max(C × (1−k/B), W × k/(B × R)) + handoff`. Staying entirely on the
incumbent costs C. Search the neighboring integers around the crossover
and the unchanged arm, then find the smallest common R in 0.001 TOP/s
steps. This optimistic model assumes linear scaling, perfect concurrency
within each role, identical capacity across assigned operations, no
contention and no added memory delays outside the stated handoff.
The 50 µs assumption is per assisted projection or attention call,
charged twice for separate short gate and up and once for long fusion.
No handoff was measured. The report also prices free handoff.

| Exclusive scenario | Replacement rate, 8K / 32K | Additional independent rate with 50 µs, 8K / 32K |
|---|---:|---:|
| FFN only, 3% below current | 33.16 / 33.22 | 1.712 / 2.204 |
| All projections, 30% below original | 37.39 / 42.13 | 6.580 / 11.783 |
| Projections and attention, 30% below original | 35.41 / 35.50 | 5.570 / 7.766 |
| Projections and attention, 60% below original | 65.70 / 65.16 | 36.851 / 38.016 |

The two rate columns describe different mechanisms. A complete replacement
owns every selected output. The second resource works **alongside** the
incumbent. A null entry in the JSON means the remaining time alone
exhausts the goal or no finite rate can pay the stated handoff.

Duplicating just the optimum 30% joint partition's packed weights would
cost 1,006 / 1,367 MiB at nine bytes per 16 coefficients over 39 layers.
The second exceeds the margin from the long AC-02 sampled peak of
10.950 GiB to 12 GiB. An upper allocation bound would still be needed
even where the sample suggests room. Direct access to the original
buffers avoids duplication only if both units accept the exact format.

## Smallest useful new test if an independent unit emerges

Fix the same assignment at both lengths. Give the second unit 1,152
channels of gate and up and 320 outputs of down. Down still reads **all**
17,408 activations after assembly. At an illustrative 2.5 additional
TOP/s and 50 µs per handoff, the model saves 3.97% / 3.01%. Delaying
the incumbent's remaining concurrent FFN work by just 2% reduces this
to 2.74% / 2.11%. A private packed copy adds 363.34 MiB. If every
input and assigned output crosses a staging boundary once, counting
the gate/up input once, payload is 16.07 / 61.22 GB per prompt. This
assumes long activation remains fused. These are logical byte counts.

1. Require an independently supported unit and original buffer access
   first. Compare every FP32 carry and BF16 result on K16 cancellation
   fixtures before timing. Then require exact full-width outputs with
   real affine weights at layers 0, 19 and 38 for 2048/2047/2044/2043 rows.
2. Compare the original complete FFN block against that fixed split in
   both orders, including conversion, activation, joining, fences and
   drain. Require a weighted block saving above 4.59% / 6.19% and at
   least 3% on the unrounded exclusive whole-prompt transfer, winning
   both orders. Any mismatch, refusal or unbounded scratch stops the test.
3. Only a later paired fresh-request trial can establish an actual gain.
   Require all forced IDs, active prompt and final KV bytes in all 240
   planes, original scoring including errors, charged setup and drain,
   no swap-outs and peak below 12 GiB. Unsupported requests stay on
   stock before mutation. Abort partially written requests. No retry on
   a touched cache. No change here authorizes a live route or K32 claim.

### Why existing resources do not qualify

* The [CPU column split](../../docs/prefill/balance/summary.json) matched
  0/120 joined results. The dedicated Metal split matched 120/120, but
  uses the same matrix path. [Two streams](../ProjectDualStream/README.md)
  saved 0.67% / −0.67% in isolated host timing. The alternate
  [SIMD API](../ProjectMixedIssue/README.md) changed 658,038 BF16 words
  on the first fixture before any timed command.
* [Five-head prefill](../../docs/prefill/m5-attention/m5attention/verified.json) already
  shared decoded slabs. The full reader took 3.31% / 4.67% longer.
  [Vector unpack](../../docs/prefill/m5-attention/controls/vector/full.jsonl) in a separate balanced isolated screen was 13.50% /
  4.48% slower. Expanded [shared tiles](../ProjectAdjacent/README.md)
  were 49.32% slower at 32K. Grouping five heads by launch order lost
  2.00% in a separate battery study. These use different controls.

### Secondary arithmetic veto

A static alternative could share a column's FP32 carry only across
identical decoded weight prefixes with the same input, initial state
and accumulator behavior. If d distinct prefixes exist at K16 step j,
all subsequent steps need at least d column updates in this scheme.
`prefix_bound` integrates this monotone lower count between supplied
checkpoints. It grants free remapping and copies. Equal codes with
different coefficients or identical suffixes do not suffice. Distinct
first K16 words for every output eliminate the opportunity. No published
census exists. Substantial exact multiplicity appears unlikely. Even
free proportional skipping would need 3.71% / 4.99% of projection time
for a 3% whole gain and 15.44% / 26.23% for the 30% goal. Do not schedule
a checkpoint scan for this hypothesis alone.
