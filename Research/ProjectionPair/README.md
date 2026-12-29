# Can one contraction carry two ordered projections?

**Retire single-word radix pairing. Keep the packed reader.** The proposed
CPU-only primitive takes a shared activation and returns the two separate
FP32 gate and up carries after each K16, before any BF16 conversion. It
works on a restricted integer domain. An information bound and an explicit
collision rule out general use. An optimistic width guard admits zero pair
candidates on the published synthetic projection and down panels.

Run with Python 3.11+ in this directory. The optional --repo argument points
at the published Review directory.

~~~sh
python3 -I -B -S test_pair.py -v
python3 -I -B -S pair.py | shasum -a 256
~~~

Expected report SHA-256 is
8cdd801f213768e03e0d709e01de82a55c7da71c5aefaf4d82a5412b95b5cdc0.
The report pins 14 published files before evaluating the pure Python
ProjectK16Cases generator. It includes the prior operator results, source
identities and all sensitivity inputs. No files, models, sessions, device
tests or dispatches are created by the analysis.

## What would change

The short route installs separate 5120×17408 gate and up projections
through scripts/first_read/m5_extended.py. Their affine4 groups have 64
coefficients and two BF16 metadata words. The vector loader in
m5_packed_source.py decodes in Float and rounds the operands before use.
The long fused helper in m5_unified_fusion_source.py already shares X
and stages 32 gate and 32 up channels in two 64×72 BF16 banks (18 KiB).
It still computes two independent dot products. Both FP32 outputs round
to BF16 before the precise activation and down path. This proposal removes
a contraction, in contrast to changing only the loader or MPP call width.
It is separate from ProjectBulkCritical's one-output narrow operands.

For exact nonnegative integer operands use P = G + R U where R is the
first power of two strictly greater than sum(X) times the range of G.
All P entries must fit BF16. For T = X·P and L = sum(X) min(G), recover
g = L + (T − L) mod R and u = (T − g) / R by integer decoding. The step
function requires every packed partial and both ordinary accumulated
results to stay within [0, 2^24]. Nonnegativity bounds every partial
regardless of reduction tree. Original carries remain separate and are
updated in original K16 order. Tests check all 1,088 prefixes against
two FP32 dots and reject invalid, negative-zero or too-wide inputs.
The cost model gives packing, validating, decoding and carrying for free.

## Rejection and the escape route

1. With fixed legal affine4 weights, gate can select x0, up x1. A scale
   of −1 and bias 15 with codes 14, 15 and a later 0 in the 64-group
   realizes these unit and zero weights. For R=256 the collision test
   obtains packed FP32 word 3f808000 on two BF16 inputs with the same
   multiset and sign/exponent at each position. The ordinary BF16 pairs
   are (3f01,3b00) and (3f00,3b01). This is why unguarded packing fails.
2. More generally, let gate sum three inputs and up the next three. Each
   triplet has digits in [128,255] shifted by 0, 8, 16 and scaled by
   2^-24. Six complementary digits 383−d and four sentinels have zero
   weight. The exact sum of the row, minimum, maximum, signs and all
   coordinate exponents stay fixed. Every product and partial is exact.
   Reading the three bytes of each sum recovers the digits. These are
   2^42 distinct FP32 output pairs. A scalar decoder given only one 32-bit
   result and those fixed signals needs at least ten more varying bits.
   This bound concerns the specified independent decoder. It does not
   preclude sharing side information across many columns or recomputing
   from X. It makes no claim about actual checkpoint inputs.
3. For a favorable signed guard, normalize each BF16 row and column to
   its primitive dyadic integer grid. For each candidate low column, set
   R from its range times the **smallest** activation L1 norm in the
   panel. Higher powers of two only worsen the following veto. If a
   nonzero coefficient g has lowest set bit l and R > |g| + (2^p−1) l,
   then g + R u for any nonzero integer u still has lowest set bit l
   and an odd part too large for p bits. Power-of-two rescaling cannot
   fix it. Ignore exponent range, signs, carry and packing costs. This
   tests this range radix with no extra centering or mixed odd rescale.
   Every low column has ≥10 forbidden positions even at p=11 and every
   high column has ≥10 nonzero positions. At least four conflict under
   **any** pairing in this synthetic population. All 317,440 projection
   and 1,079,296 down directed within-panel candidates fail. Down models
   pairing output columns, independent of the gate/up example.
4. Could a second X-dependent correction be shared? Treat columns i and
   i+16 as a synthetic pair. Grant each pair one private mixed dot plus a
   common linear correction. To recover two independent ordinary dots
   for all X by linear decoding, the correction vector must be in their
   span. Every two disjoint fixed pairs have rank four across all 168,960
   tests. Their two-dimensional spans intersect only at zero. More
   generally, the first eight pairs span 16 dimensions in every panel.
   Eight private dots therefore need ≥8 additional shared linear forms,
   even with real algebra and free reconstruction. Exact integer minors
   and elimination check rank. A positive common-offset case remains open.
   This excludes sharing one correction in this fixed layout. A different
   pairing, joint cross-pair decoder, sparse corrections, larger window,
   nonlinear encoding or correction amortized beyond this window needs
   separate accounting. Even rank success would not prove FP32 order.

## Cost and alternatives

AC-02 matched 1,024 IDs and four cache audits. Correct fields were 15/16
and 4/16 respectively. Means retain all answers. The separate older
tail traces price gate/up as its GPU command sum times AC-02 current mean
divided by profile duration. Commands overlap, include stalls and exclude
the final token. The long trace includes activation. Assigning this entire
charge to arithmetic and scaling linearly is deliberately optimistic.

| Seconds or percent | 8,192 | 32,704 |
|---|---:|---:|
| AC-02 observed first ID, original → current | 10.320 → 8.255 | 54.256 → 45.091 |
| Modeled gate/up charge, layers 0–38 | 3.652 | 14.983 |
| Still needed for 60% from original | 4.126 | 23.389 |
| Perfect 2× pairing, saved vs original | 37.71% | 30.70% |
| 17 instead of 32 equally priced dots | 36.60% | 29.84% |
| 24 instead of 32 equally priced dots | 28.86% | 23.79% |
| Eligible time needed at 2× to reach 30% | 56.43% | 94.94% |

Charging the failed fast attempt as well as the original on each miss
increases those last thresholds to 78.21% and 97.47%. These are
counterfactuals. Even free gate/up alone misses 60% in this model.

The original two coded planes cost 95.625 MiB per layer. One mixed BF16
plane costs 170 MiB, two expanded planes 340 MiB. Under ProjectRouteBudget's
full mapping charge, original G64 pitches 9,728 and 33,792 and the 12 GiB
threshold, retaining 39 mixed planes in addition to stock exceeds the
budget by 2,823,340,032 and 3,932,209,152 bytes. Even replacing the
original pair loses fallback and exceeds 32K capacity by 21,676,032
bytes before chat, scratch and other costs. One streamed layer avoids
that specific veto but its radix can depend on X, so reuse is unproven.
These are capacity scenarios, never physical peak attestations.

**What could reopen the question.** A genuinely native dual-result
packed affine operation could consume two U4 coefficient streams, apply
their individual BF16 rounding and update **two independent** FP32
accumulators from one X. Require evidence of this lowering before another
job. A single wider BF16 call already lost 0.156% / 0.061% in operand-01.
Expanded full K and palette approaches lost 48.68% / 42.86% and
68.80% / 61.85% in their primary operator comparisons. Word extraction
saved 2.53% / 2.71% locally. None supplies this missing capability.

First compare every original ordered K16 FP32 word, both BF16 projections
and the activation at 2048/2047 and 2044/2043 rows. For 3% off current
wait require ≥33.46 / 33.36 useful gate/up TOP/s under this pricing,
including setup, decoding, checks, tails, synchronization and fallback,
in both orders. For 30% off original require ≥43.45 / 57.78. These
thresholds use four operations per pair per K, with no padding credit.
Passing would still need whole-reader fresh G64 trials with unchanged
layer 39, all IDs, active prompt and final KV bytes, quality, pressure
and memory checks. Preserve the registered M5 native paths and stock
MLX for all unsupported requests. Never retry a touched cache. No such
new primitive or measured speed is established here.
