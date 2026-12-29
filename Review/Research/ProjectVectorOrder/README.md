# Could ordinary vector arithmetic share NAX work?

**Retire the five tested reductions.** Assigning disjoint strips of whole
output elements to FP32 vector lanes could avoid a split-K join. Each
output would have one owner. All five simulated policies disagree with
the published NAX FP32 digest on both mixed-exponent BF16 fixtures.
The arithmetic check alone stops this proposal before GPU work.

## Reproduce

From the research root with Python 3.11+ and its standard library, run

```sh
D=Research/ProjectVectorOrder
python3 -I -B -S "$D/test_order.py"
python3 -I -B -S "$D/order.py" | cmp - "$D/report.json"
```

[order.py](order.py) verifies eight SHA-256 pins in PINS, also recorded
in [report.json](report.json). It reads only the three public hot-panel
sources, two [hot-01 records](../../docs/prefill/project-cycle/evidence/hot-01/records/),
[AC-02 verification and sensitivity](../../docs/prefill/project-cycle2/evidence/ac-02/)
and the [arithmetic report](../ProjectArithmeticRates/report.json).
No private files, SDK, GPU, compiler or model are required.

## What failed

Recreate the unsigned 32-bit input generator and output order from
[the host](../../scripts/first_read/project_hot.mm#L36) and
[the shader](../../scripts/first_read/project_hot.metal#L26). Compare
eight distinct 16-row panels of each shape. Each repeats the same
32 products, in order, for K/32 iterations. Every BF16 product is exact
in FP32 on this finite exponent range. Width one adds products serially
with a round to FP32 after each addition. Widths 2, 4, 8 and 16 first
add adjacent products in balanced binary trees of that width with FP32
rounding at each node. Add the resulting sums in ascending order into
the FP32 accumulator. No tree crosses a K16 boundary.

The implementation uses a binary32 array store for each rounding. Two
binary32 terms with nearby exponents can be added exactly in binary64.
For exponent gaps above 25, the small term cannot change the binary32
result even at the narrower spacing just below a power of two. The
host must pass the IEEE format and ties-to-even checks. Both control
digests for the exactly summable dyadic fixture match. All possible
dyadic partial sums are integer multiples of 1/64 with magnitude below
2²⁴ in those units.

| Mixed BF16 fixture | Output words | NAX FP32 digest prefix | Serial digest prefix | Policies matching NAX |
| --- | ---: | --- | --- | ---: |
| 16 × 64, K=5120 | 8,192 | 7de27a5cdff5 | 83de60769de7 | 0/5 |
| 16 × 32, K=128 | 4,096 | 0d52ceb29656 | 2d3601d0f40d | 0/5 |

The archive contains a final FP32 digest per fixture. A different digest
proves at least one different FP32 word per policy and fixture. It does
not locate that word or establish a BF16 discrepancy against NAX. Those
counts are null in the report.

The following **within-simulation** counts compare each tree with
the serial vector calculation. Each cell gives FP32 differences followed
by differences after a nearest-even BF16 cast. The JSON gives the first
zero-based seed, row, column and word pair for every nonempty comparison.

| Tree width | Projection vs serial | Query × key vs serial |
| ---: | ---: | ---: |
| 2 | 8,123 / 10 | 3,109 / 1 |
| 4 | 8,161 / 10 | 3,346 / 1 |
| 8 | 8,138 / 9 | 3,352 / 1 |
| 16 | 8,139 / 9 | 3,327 / 1 |

For example, at projection seed 0, row 4, column 40, serial gives BF16
45c9 and the width-16 tree gives 45c8. This tests ordinary vector
arithmetic only. It says nothing about the distinct SIMD-group matrix
instruction in [ProjectMixedIssue](../ProjectMixedIssue/README.md), the
precise internal NAX order, task outputs or the full-precision left operand
of PV. It tests neither independent issue nor physical throughput.

## How much independent work would be needed?

For each length count the useful products in 39 layers over the first
n−1 input IDs as in ProjectArithmeticRates. Charge two operations per
multiply-add. Let C be current AC-02 time, G the original-relative goal,
W the selected useful operation count and f its transferred fraction of
current time. Keeping other work fixed leaves T = G − C(1−f). Even with
perfect simultaneous service and unchanged primary throughput, a second
resource must supply W/T − W/(Cf). Its share of work is 1 − T/(Cf).
The endpoints transfer inclusive and exclusive shares from earlier
dictionary command traces. These are conditional effective rates.

| IDs | Scope | Useful trillion ops | Extra TOP/s for 30% | Extra TOP/s for 60% |
| ---: | --- | ---: | ---: | ---: |
| 8,192 | Projections + attention | 237.83 | 4.59–4.71 | 33.68–35.00 |
| 32,704 | Projections + attention | 1,269.67 | 5.62–5.89 | 33.21–35.55 |
| 8,192 | Projections only | 211.03 | 5.59–5.77 | 48.63–51.20 |
| 32,704 | Projections only | 842.54 | 10.52–11.05 | 165.40–195.26 |

At the 30% goal the second resource would need about 13% and 16% of the
combined work respectively. Limiting it to projections raises those
fractions to 15% and 26%. Neither calculation measures spare execution
capacity. Shared bandwidth, unpacking, additional synchronization or
reduced primary throughput can all make the split worse. A different
primitive would first have to pass exact arithmetic checks and then
demonstrate the required combined rate with real data movement included.
No device trial, first-token credit or release decision follows.
