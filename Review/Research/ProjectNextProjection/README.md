# Seven block products for the M5 prompt reader

**Stop before a device trial.** A rank-seven (Strassen) split can remove
enough matrix operations in principle. It loses information even when all
its BF16 input additions are exact. Changing how the seven rounded FP32
products are combined cannot recover the missing bits.

## Why test this route

Earlier [full-K, palette and stream](../ProjectAmdahl/README.md) and
[producer](../ProjectProducers/README.md) screens kept the full multiply
count. This proposal retains the current [per-weight BF16 decode](../../scripts/first_read/m5_packed_source.py)
and replaces eight quadrant products by seven. A depth d recursion uses
the fraction `r = (7/8)^d` of the original multiply-adds. Count all seven
projection roles across 39 full layers and the first n−1 positions.
Keep attention, stored history and final-token processing fixed.

The test reconstructs the projection command unions in the two earlier
AC dictionary traces, then applies their shares to the
[paired AC means](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json).
The ranges give overlap first to projections and then to other stages.
Credit the entire selected time in proportion to multiply count, including
the fused 32K activation. Assume unchanged per-operation rate, free
transforms, guards and scheduling. These are favorable cost scenarios.

| Input | Current → 30% goal, s | Required projection cut | Minimum levels | Ideal wait at that depth, s | Required prechecked coverage |
|---|---|---|---|---|---|
| 8,192 | 8.255 → 7.224 | 15.22–15.44% | 2 | 6.668–6.690 | 64.92–65.86% |
| 32,704 | 45.091 → 37.979 | 25.68–26.23% | 3 | 35.951–36.142 | 77.81–79.48% |

For required projection cut q, an exact precheck must admit at least
`q/(1−r)` of the selected time. Trying the fast path first and recomputing
failures requires `q+r`, up to 92.00% and 93.23%. At the indicated depths
the ideal 60% targets of 4.128 s and 21.702 s remain out of reach.

For padded M=2,048 the leaf sizes through depth three remain multiples
of 64 in M, K and N. Straight recursion charges five left, five right
and eight output matrix additions per internal node. Rebuilding the
transforms per chunk adds 322 billion and 2.72 trillion scalar additions
at the two selected depths. Materializing both gate and up BF16 weight
leaf sets at once would occupy 1,041 and 1,822 MiB per layer respectively.
The 32K amount exceeds the headroom at the earlier sampled 10.95 GiB peak
if simultaneously live. Streaming can trade storage for work. None of
these counts measures physical traffic or hardware peak.

## Counterexample

Write the input quadrants as `[[a,b],[c,d]]` and the decoded weight
quadrants as `[[e,f],[g,h]]`. Take one coordinate per output quadrant.
Only channels 0 and 16 of each K half can contribute.

* Set a to (1,0), b to (0,t), and c and d to zero. Compare t=0 with
  t=2⁻²⁵. All are normal BF16 values or zero.
* Set e and f to zero at those channels, g to (−1,−1) and h to (1,1).
  Each uses a legal group of 64 affine4 codes. Code 14 and scale −1 with
  bias 15 decode to 1. Reversing the two metadata signs gives −1. Use
  code 15 for zero and code 0 at an inactive channel to supply the other
  endpoint. The remaining K coordinates can have zero activations.
* Both inputs yield the same seven FP32 words corresponding to
  `(1,0,−1,0,1,0,0)`. In particular `(a+b)h` accumulates 1 followed by
  t across two separate K16 steps. Rounding 1+t to nearest FP32 gives
  1 in both cases. No step has two nonzero products. All input
  combinations remain exactly representable in BF16.
* The stock upper-right output is `af+bh = t`. Its BF16 words are
  `0000` and `3300`. The upper-left also differs. The test verifies
  all four outputs, each intermediate word and a positive case with
  t=2⁻²³. This is a source-arithmetic witness under ordinary binary32
  rounding. It makes no claim about a particular checkpoint's frequency
  of these values.

Even a weaker guard checking only the five BF16 left transforms rejected
all eight mixed-exponent blocks from the [existing synthetic generator](../../scripts/first_read/project_hot.mm).
It accepted all eight dyadic blocks. These are 16-row, repeating K32
stress fixtures. Passing that guard alone is unsafe by the collision.

Splitting *inside* each original K16 step would produce K8 leaves.
Padding each separately to the same K16 primitive costs 7/4 as many
issued multiply slots at level one, growing as `(7/4)^d`. Restricting
linear transforms to the output axes alone also cannot reduce the number
of arbitrary independent dot outputs. One nonzero K coordinate can select
any single output cell, so fixed linear recombination must span all M×N
coordinates. This argument does not rule out exploitable structure in
specific weights, extra side information or a different primitive.

Reopen only with a correction or certificate that distinguishes both
witnesses and preserves every original FP32 and BF16 word. Require the
coverage above with all checking, conversion and fallback charged before
considering fresh paired requests, exact IDs and active cache audits.

## Offline check

From the coordinator checkout use Python 3.10+ and the eight pinned
repository inputs in [proof.py](proof.py). The script writes JSON to
stdout. It needs no model, device, generated header or third-party package.

~~~sh
D=Research/ProjectNextProjection
python3 -I -B -S "$D/test_proof.py"
python3 -I -B -S "$D/proof.py"
~~~
