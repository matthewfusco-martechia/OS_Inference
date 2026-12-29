# Can a byte matrix and sparse exceptions replace a projection?

**Stop before a device trial.** Two exactly represented integer packets
give the wrong result at the first K16 boundary of a published M5 case.
Even granting an instruction that restores the original reduction, a byte
core shared by the existing 16 rows covers at most one of sixteen channels
in every synthetic bulk panel tested. Keep the existing G64 readers and
their ordinary fallback. Nothing is registered or enabled.

From the repository root, Python 3.11+ suffices.

~~~sh
python3 -I -B -S Research/BytePackets/test_route.py -v
python3 -I -B -S Research/BytePackets/experiment.py | shasum -a 256
~~~

Expected digest 512efc9ee6eeaeadb22e8337009b8240fd0fa137b4cf8d604f04b513eab18d4f.
The script reads pinned public sources, aggregate decisions and the
synthetic operand plan enumerated in experiment.py. It has no model, SDK,
native binary, reader, lock or launch dependency.

## What the prototype does

The installed [packed operator](../../Review/scripts/first_read/M5Packed.swift)
uses a 16×32×16 contraction with FP32 carry and BF16 inputs. The
[affine4 loader](../../Review/scripts/first_read/m5_packed_source.py)
decodes each 64-channel group before the contraction. The
[32K gate/up operation](../../Review/scripts/first_read/m5_unified_fusion_source.py)
keeps separate carries through BF16 rounding and the activation. Six
K=5,120 projections cover Q/K/V, O and gate/up. Down uses K=17,408.
The budgets cover 39 full layers and leave the last layer, held token,
cache, attention and decoding unchanged.

[BulkCritical](../../Review/Research/ProjectBulkCritical/README.md)
tested individual dots and complete or fixed contiguous strips. Here
the backend may choose **any noncontiguous subset of K** per
contraction for a single byte instruction and leave exceptions in BF16.
No K16 boundary moves. Allow reciprocal channel rescaling to redistribute
range between the operands. For retained channel k require

~~~text
X[r,k] = a[r] q[k] U[r,k]
W[c,k] = b[c] V[c,k] / q[k]
~~~

packets.py constructs actual row-major sign-magnitude packets including
negative zero, independent dyadic scales, a common lane list, reciprocal
power-of-two channel factors and the remaining raw BF16 operands. It
checks every decoded word. The CPU test verifies all 1,536 FP32 carry
positions of the exact three-step positive control. A representation
failure must keep the ordinary operation before changing any output.

## Two independent refusals

**Arithmetic.** Use [parity-01](../../Review/docs/prefill/project-cycle2/evidence/parity-01/verified.json)
and its registered synthetic cancel_a input. Row and output zero on
panel zero give products [2²⁶, 1, −2²⁶, 1, 0, …]. The entire tile fits
two exact even/odd packets. Even channels sum to zero, odd channels to
two. Even an exact sum of these two contractions gives FP32 40000000
and BF16 4000. The published Metal carry at that location is FP32
00000000, which rounds to BF16 0000. The new packet result is computed
offline. Reconstructing products after an integer dot cannot be assumed
to preserve the instruction's internal rounding. No rearrangement of
two already computed terms 0 and 2 fixes this.

**Coverage.** Grant magnitudes through 255, arbitrary signs and arbitrary
nonzero real factors a, b and q. Even discard W entirely for this veto.
If two nonzero lanes k,h are jointly represented in two rows i,j, then

~~~text
| X[i,k] X[j,h] / (X[i,h] X[j,k]) | = | U[i,k] U[j,h] / (U[i,h] U[j,k]) |
~~~

Both reduced numerator and denominator must factor into two integers at
most 255. Cancellation can only divide those factors. Zeros pass this
test unconditionally. For each lane pair find the maximum clique of
compatible rows. For row count 16 or 8 retain only lane pairs reaching
that count. A second clique upper-bounds the number of simultaneous
lanes. This even permits inconsistent scales and different row choices
on every edge, so acceptance proves no legality. Tests check the search
against all 1,024 five-vertex graphs.

| Synthetic class | Panels | Lane pairs checked | Largest shared count, all 16 rows | Largest shared count, any 8 of those rows | Mean 8-row upper fraction |
|---|---:|---:|---:|---:|---:|
| Projection | 320 | 38,400 | 1 | 8 | 29.49% |
| Down | 1,088 | 130,560 | 1 | 4 | 16.35% |

These are deterministic [synthetic operands](../../Review/Research/ProjectK16Cases/README.md).
No measured checkpoint coverage follows. The bound concerns shared lanes
in this factorized family. Different lanes per individual cell, independent
additive offsets beyond byte zero points and regrouping rows across input
tiles need separate proofs.

## Backend decision

One surviving regular lane leaves at least 15 exceptional ones. An
ordinary masked K16 still pays for a complete invocation. Even a
hypothetical perfectly compact 2× core with free conversion and linearly
priced exceptions could save only 3.125% of this work if coverage
transfers. The [published command pricing](../../Review/Research/ProjectBulkCritical/report.json)
needs 7.42% / 9.98% coverage at 2× to save 3% of the current 8K / 32K
waits. The one-lane cap is 6.25%. A full-width byte invocation at half
price plus independently compact exceptions needs **more than half**
of the lanes even to break even. Neither eight-row maximum clears that.
No byte rate, physical issue count or request improvement was measured.

The known alternatives also lack a qualifying primitive. The mixed K8
operator failed at K16 with 976,381 changed FP32 and 658,038 changed
BF16 words. The contiguous MPS U4 call completed but changed 35,614,124
FP32 values. Direct register unpack lost about 24% and the wider K64
collective lost about 50% / 47%. See the pinned source decisions in
experiment.py. None demonstrates an independent exact correction engine.

Reopen only for an instruction that restores individual full BF16 products
and signs **before** the unchanged reduction with a demonstrated
advantage at actual lane granularity. Start with this cancellation witness
and every ordered FP32 prefix. Before transfer require the real affine4
operands, all seven roles, full and tail shapes, both launch orders,
packing, exceptional work, storage, memory pressure, original active KV
and all original outputs including task errors. Even doubling projection
service alone misses the 60% objective. No new operator or reader run is
warranted for this decomposition.
