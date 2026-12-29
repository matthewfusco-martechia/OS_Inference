# Can a lossless byte path take over the bulk projections?

**Keep the current BF16 K16 path. No new device trial is justified.**
A single narrow dot with shared rescaling fails a necessary representation
test on every one of the 1,408 frozen projection and down panels. Even an
ideal 2× replacement of *all* bulk projections misses the 60% objective at
both lengths. These are CPU checks on public synthetic operands and modeled
sensitivity to earlier measurements. Actual coverage on a checkpoint and
support for a faster exact primitive remain unknown.

## Replay

Run with Python 3.11+ from the research root. No model, SDK, live receipts
or external data are used.

~~~sh
D=Research/ProjectBulkCritical
python3 -I -B -S "$D/test_bulk.py" -v
python3 -I -B -S "$D/bulk.py" | cmp - "$D/report.json"
~~~

[bulk.py](bulk.py) authenticates each source before using it.
[report.json](report.json) includes the public digests, unrounded controls,
full coverage curves including a 1% checking tax, and exception counts.
Tests include source tampering, zeros, nonfinite words, rational scaling,
whole-block rounding, command overlap and a full replay.

## The physical work needed

The [AC-02](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json)
first-ID means retain all four documents per arm, including wrong answers.
Use layers 0–38 and n−1 rows. Leave layer 39, final ID, attention and
unassigned work unchanged. Take the separate AC dictionary command traces
through [SpeedFrontier](../ProjectSpeedFrontier/frontier.py). Keep stages
1, 5, 7 and 9 only. Divide concurrent eligible intervals equally among their
commands and discard intervals overlapping any other stage. Scale each
charge by current mean / profiled duration. This gives **6.675 / 27.112 s**
of **8.255 / 45.091 s**. Commands include overhead and stalls. Crediting all
of that time to the matrix work is favorable. These are estimates transferred
between runs, not per-instruction clocks.

| Fresh IDs | Original → goal (s) | Still needed (s) | All projections required | Charged time at 2× | Minimum work at 2× | Minimum work if free |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 10.320 → 7.224 | 1.030 | 1.183×, 37.39 TOP/s | 30.87% | 29.02% | 14.23% |
| 32,704 | 54.256 → 37.979 | 7.112 | 1.356×, 42.21 TOP/s | 52.47% | 50.12% | 24.78% |
| 8,192 | 10.320 → 4.128 | 4.126 | 2.619×, 82.83 TOP/s | 123.65% | impossible | 59.45% |
| 32,704 | 54.256 → 21.702 | 23.389 | 7.283×, 226.79 TOP/s | 172.54% | impossible | 83.90% |

For a factor r, require accelerated time ≥ (seconds needed + setup)/(1−1/r).
For minimum physical work divide each command uniformly among its padded
64³ blocks, then let an oracle buy the costliest blocks first. Count the
last block in full. No prediction of hot blocks is available. This optimistic
ordering and the uniform price within a command are assumptions. A block is
32 source calls of 16×32×16, with two operations per multiply-add. The
12,881,756,160 / 51,527,024,640 calls include the short last tiles.
Rates here are padded equivalents. No hardware instruction counter or
silicon peak is implied.

A persistent one-byte copy of these seven weight tensors over 39 layers
alone takes 11.997 GiB. Even *replacing* the packed weights and adding
only the logically active G64 KV after 64 predictions exceeds 12 GiB by
377,244,672 / 1,506,757,632 bytes. This rules out full simultaneous
residency under that budget. Mapping, eviction, streaming, scratch and
actual peak footprint differ. Any candidate must stream from the existing
affine4 weights and charge all conversion, metadata and fallback.

## A stronger rejection than a single bad quantization level

The [loader](../../scripts/first_read/m5_packed_source.py#L20) rounds
affine values to BF16. The [long gate and up path](../../scripts/first_read/m5_unified_fusion_source.py#L28)
uses paired 32-column halves and rounds the two products before activation.
Keep those values and every ordered K16 FP32 carry. Instead of moving
affine arithmetic after a dot as in [ExactCodes](../ProjectExactCodes/README.md),
try factoring the *already rounded products* into one faster narrow dot.

For each output and K16 step grant any nonzero real scale c, even a different
one for every output. For FP8 or signed INT8 grant arbitrary per-term signs
and powers of two too. Every nonzero exact product must equal
`c × sign × 2^e × u × v`. E4M3 and E5M2 significands have no prime factor
above 15. Signed bytes have none above 127, including −128. For any two
terms the ratio cancels c. Remove all primes up to the limit from each
absolute BF16 significand and multiply the residuals for the two operands.
All nonzero tags in the dot must match. An arbitrary reciprocal K rescaling,
row scale or column scale cannot repair a conflict. For example, input ones
and two legal decoded weights 1 and 239/256 give tags 1 and 239. A common
factor of 239 across *all* terms is harmless for this test.

For unsigned byte products also test a common grid with arbitrary signs
but **without** independent shifts. Express magnitudes in a shared dyadic
unit. Their maximum divided by their gcd cannot exceed 255², even if
the common real scale is unknown. Both tests grant zeros for free. Passing
either necessary test says nothing about exact carry, signed zero, exponent
range or device support. Arbitrary per-product multipliers, additional
cross terms and a different exact reduction proof are outside this veto.

| [Frozen synthetic cases](../ProjectK16Cases/README.md) | Panels | Entire panels surviving FP8 / S8 / U8 | Minimum exceptional products FP8 / S8 | S8 mixed output updates |
|---|---:|---:|---:|---:|
| Projection, K=5,120 | 320 | 0 / 0 / 0 | 64.02% / 16.77% | 155,085 / 163,840 |
| Down, K=17,408 | 1,088 | 0 / 0 / 0 | 63.94% / 16.78% | 527,155 / 557,056 |
| QK, K=128 | 8 | 0 / 0 / 0 | 86.53% / 32.75% | 4,088 / 4,096 |

At least nonzero count minus the most frequent tag count need different
handling for a single shared scale. For dense A, two K columns supporting
the same nonzero B output must also have proportional tag vectors across
all 16 rows. The largest equal group after dividing each column by its
gcd bounds support for **any** such B. On 1,171/1,408 projection and down
panels even S8 permits at most one nonzero per B output. These are
deterministic stress fixtures. None of the frequencies estimates model data.

Even permitting a new scale for every four K positions of *each output*,
strips containing mixed tags cannot all use S8. Weighting the two fixture
classes by padded work leaves at most **48.19%** unrefuted at K4,
**22.98%** at K8 and **5.35%** at K16. If the K4 fraction transferred,
with free selection and no repair overhead, even a 2× path would miss
the long 50.12% physical floor. For K16, uniform pricing implies only
2.16% / 1.61% off current waits at 2×. Replaying a correction after an
already rounded prefix cannot be assumed equivalent. QK is a secondary
stress case only. No combined attention credit or PV substitution is used.

## What could reopen this

The [K64 collective](../ProjectDeviceMatrixPlan/README.md) took 49.97% /
46.86% longer on the real-weight bundle. [Half conversion](../ProjectHalfExact/README.md)
left hot arithmetic near 32 useful TOP/s and lost more when charged.
[Pointwise convolution](../ProjectPointwise/README.md) missed its own
synthetic gate. [Vector additions](../ProjectVectorOrder/README.md) missed
FP32 witnesses. Keep these separate from whole-request evidence.

1. Require a documented primitive that restores varying *per-product*
   exponents, signs and full significands **before** the ordered reduction,
   or an exact mixed path with measured coverage. No such faster route is
   demonstrated here. For a new narrow proposal first run the above veto.
   A supposedly all-fast route must explain the mixed tags without a second
   late add. Require the [K16 parity ABI](../ProjectK16Cases/README.md) on
   all nine cases, exact every FP32 prefix and BF16 cast against the current
   primitive, including zero signs, cancellation and tails.
2. Only if the primitive survives, instrument one matched operator screen
   using [the prior real-weight shapes](../ProjectDeviceMatrixPlan/README.md).
   Count actual admitted and executed blocks per role, layer, chunk and
   width, including fallback. Preserve all seven roles and both gate/up
   halves. Price aggregate coverage by command and stop if even zero-cost
   execution cannot clear the desired floor. Time unpack, checks, any
   metadata, mixed execution, joins and writes in both orders. For the 30%
   hypothesis require at least 15.44% / 26.24% net projection savings and
   no higher peak. A 3% current-wait pilot alone cannot substantiate it.
3. Any further claim needs independent, whole-request same-AC trials,
   zero reuse, exact 64 IDs, all active state bytes after prompt and finish,
   all original scores and failures, strict memory and swap checks. Keep
   the stock reader on unsupported input or hardware. Never retry a mutated
   cache. No live authority, timing credit or reader change follows here.
