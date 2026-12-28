# Is there enough avoidable work in 32K attention?

**Keep the existing resident kernel.** The only distinct shortcut identified
here removes some scalar rescaling. Its cost and eligibility are unknown.
It leaves every QK and PV multiply in place. There is no evidence it would
close the fresh-read gap or justify another device trial.

## What the measurements resolve

The [paired AC controls](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json)
give 54.256 s original and 45.091 s current to the first prediction on
32,704 fresh IDs. They use the group-64 profile. The [earlier instrumented
dictionary](../../docs/prefill/project-cycle/evidence/tail-32704/verified.json)
took 44.965 s. Its GPU commands cover the first 39 layers. These are
different runs. The scenarios below transfer only the earlier command
shares to the paired AC mean. They make no K32 or shared-session claim.

| Profiled command set | Useful work, trillion operations | GPU union, s | Useful TOP/s |
| --- | ---: | ---: | ---: |
| Seven projection roles, including fused activation | 842.54 | 27.614 | 30.51 |
| Resident attention including softmax, chunks 1–15 | 425.45 | 15.981 | 26.62 |

Each valid multiply-add earns two operations. Resident shapes range from
26.15 to 27.83 useful TOP/s by chunk. The 585 resident calls take 15.633 s
excluding overlap with other commands. The first chunk, 0.272 s of dense
conversion, cache writes, last layer and held-out final token stay charged.
No separate QK, softmax, PV, memory or stall counters were captured.

Each 16-row SIMD group keeps its Q fragment and works through 32-key
slabs. The [generator](../../scripts/first_read/m5_attention_next_source.py#L64)
and [full-tile split](../../scripts/first_read/m5_core_stage.py#L124)
preserve eight ordered K16 score steps, scale, max, exponential, sum and
output rescaling. Two ordered K16 value updates per output pair follow
before advancing. The output and normalization depend on the previous
slab. Padding costs only 0.48% of issued matrix positions. The 26.09 billion
logical row updates rescale 3.340 trillion output elements. These counts do
not identify a saturated unit. The generated header is private. This
review checks the committed generators, registered header identity and
schedule evidence.

The [repeated-operand helpers](../../docs/prefill/project-profile/hot-tensor.md)
share the projection and attention NAX helper. They reached 32.93 TOP/s
for BF16 QK and 32.16 for FP32-probability × BF16-value PV, with long
K=4096 chains and without the online dependencies. Pricing the actual
padded work at those rates gives 6.49 + 6.65 = 13.14 s. This is a favorable
sensitivity case. The gap includes different operand reuse, resets, loop
length, softmax, synchronization, stores and overlap. It cannot establish
time spent in softmax or a hardware ceiling. Earlier contiguous panels saved
only 0.38% in the engine and lost one document. Lookahead and adjacent
sharing increased isolated time by 73.55% and 49.32%, respectively.

## What would need to change

Using exclusive and inclusive resident shares gives the following
conditional bounds. The model holds all other work fixed.

| Change from current | Predicted whole prompt |
| --- | ---: |
| Match the projection rate on useful QK and PV, all costs included | 43.01–43.36 s |
| Achieve the repeated-helper rates on padded QK and PV, all other resident costs hidden | 42.20–42.55 s |
| Delete all resident command time | 29.07–29.41 s |

The 30% goal is **37.979 s**. Saving the required 7.112 s leaves only
8.56–8.91 s for resident attention. This requires 1.80–1.83× speed or
47.73–49.68 useful TOP/s with softmax and movement included. The 60%
goal is **21.702 s**. Even free resident attention leaves 7.36–7.71 s
to cut elsewhere. Closing the larger gap needs a joint improvement in
projections and attention. Reopen a large attention redesign for a
primitive that can demonstrate this throughput with the actual K16
accumulator order and the online update intact, or a proof that it can
remove substantial matrix work without changing those words.

### Why a parallel merge is unsafe

Consider the fourth query of chunk 1, absolute row 2,047. Give all its
2,048 visible positions equal zero logits. The denominator is 2,048.
In one V channel place 1, 2⁻²⁵, −1 and 2⁻²⁵ at rows 0, 32, 1,024 and
1,056 and zero elsewhere. Each nonzero is in its own slab. In binary32
round-to-nearest-even the current ordered sum is 2⁻²⁵. Independently
accumulating the two contiguous halves gives 1 and −1, whose sum is zero.
After division the BF16 words are **2d80** and **0000**. No mask, overflow,
underflow or score differences are needed. This is a source-arithmetic
witness on representable inputs. It invalidates general reassociation,
without claiming that this input occurred in a model run.

### One narrower idea and its stopping condition

Skip only `Otile.template row_bin_op<MulOp>(factor)` when every actual
rescaling factor in a SIMD group has FP32 bits for +1. Keep the entire
denominator, score and PV path, and all barriers. Do not infer identity
from equal maxima alone. A correct bypass would require finite normal
accumulators or proof that the compiler treats zero signs and subnormals
identically. Otherwise take the original multiply. Value-dependent control
flow also requires separate review before any use on sensitive inputs.

Limit a hypothetical bypass to complete query tiles and fully visible key
slabs after slab zero. At most 3.206 trillion multiplies qualify, 96.0%
of rescale expressions and under 0.76% of matrix operations by count.
Under a toy model of independent continuous scores across slabs and
queries, the chance all 16 maxima stay fixed on one-based slab b is
`((b−1)/b)^16`. Weighting by the actual schedule gives 85.41% coverage
before any numerical checks. Actual coverage could be zero. Scalar and
matrix counts cannot be converted to time at a common rate.

To save 10% of conversion plus attention, the prior isolated gate,
rescaling would have to consume **11.9% of resident time** under that toy
coverage and uniform cost, with free checks. Saving even 3% of the whole
prompt takes 47–53% of the entire modeled gap to the hot helper scenario.
There is no measurement of such a rescale cost or sufficient coverage.

If new evidence shows enough eligible exposed time, first test one full
query tile after the first 32 keys. Include unchanged maxima, one changed
row among 16, all changed, near-unit factors, signed zero and subnormal
accumulators. Compare every FP32 word after the conditional operation and
after PV against the original at every step. Stop on one difference or
an ineligible bypass. Only then consider the [18-shape comparison](../ProjectAdjacent/README.md)
with the converter, full BF16 checks and unchanged fallback, followed by
paired real requests with exact IDs and active-state hashes. No change to
an engine or registered study is made here.

## Offline checks

Use only Python's standard library and the twelve pinned files listed in
[attention.py](attention.py). The [report](report.json) includes both
overlap cases. The script reuses the prior command-union and geometry
functions and reads the verified AC means. It runs no hardware work.

~~~bash
R=Research/ProjectAttentionBudget
python3 -I -B -S "$R/test_attention.py"
python3 -I -B -S "$R/attention.py" | cmp - "$R/report.json"
~~~
