# Would reordering the compressed weights speed up a fresh read?

**Retire this layout.** The [M5 Pro comparison](../../docs/prefill/project-cycle2/evidence/locality-01/verified.json)
matched all checked outputs but missed the speed gate at both lengths.
The following analysis describes the original hypothesis.

The proposed change stores each tile of
4-bit codes next to its original scale and bias. This reduces the spread
of addresses at one instant. The whole reduction still visits every byte
and performs every multiply. Only a matched measurement can establish
whether the current stride wastes appreciable time.

## What would change

Use the seven [projection shapes](../../scripts/first_read/M5Unified.swift#L35)
in layers 0–38. For each 64-output panel and successive group of 64 input
channels, store 64 rows of 32 code bytes, then 64 pairs of the original
two BF16 coefficient words. Each tile occupies 2,304 bytes, a multiple of
256. For the [long fused path](../../scripts/first_read/m5_unified_fusion_source.py#L28),
store 32 gate and 32 corresponding up rows. Each of the two lanes per row
still reads 16 code bytes and the same pair. Change only the source
addresses in `QuantizedBlockLoaderStaged`. Keep the [affine arithmetic](../../scripts/first_read/m5_packed_source.py#L20),
18 KiB scratch, barriers, K16 order, BF16 rounding, activation and row tails.

Assuming aligned plane bases, one tile spans 192 distinct 128-byte address
regions in the original and 18 reordered. Across a full output panel the
counts are identical at 1,440 regions for K=5,120 and 4,896 for K=17,408.
The test checks source group identity, inverse offsets, alignment, coverage
and bounds. These are hypothetical address regions. The traces supply no
cache-line, transaction or DRAM measurements.

The [scale/bias experiment](../../docs/prefill/metal-next/README.md) left
the code plane in place. [Lane ordering](../../docs/prefill/low-precision/README.md)
rearranged decoded scratch. [Word extraction](../ProjectWordDecode/README.md)
changed the unpacker. None of those results tests this combined compressed
layout. [Wider chunk projections](../../docs/prefill/stream/README.md)
already lost at both lengths, so keep existing chunk widths.

## Bytes and timing scope

Each full layer has 330,301,440 coefficients, 165,150,720 code bytes and
20,643,840 metadata bytes. A second complete layout adds 7,245,987,840
bytes (6.75 GiB). Under the 12 GiB screen, adding to AC-02's sampled peaks
would leave room for at most **14 of 39 layers at 8K and 6 at 32K** if all
other usage stayed fixed. There is no margin for unobserved peaks in that
calculation. One streaming transformation reads and writes 14.49 GB.
Repeating for every chunk costs 57.97 or 231.87 GB of logical movement.
Layers have different weights. Reuse is possible within a layer over its
row tiles, then across chunks or requests with the very same weights.

A true replacement needs an independently validated, single resident
weight representation. Keep the source checkpoint immutable. Bind any
derived data to its exact input digest, layer, role, layout version and
shape. Verify every code and metadata word by inversion before use.
The held-out token, decoder and MLX fallback also consume the original
weights. They would need compatible reads or a bounded inverse conversion
with all transition costs charged. An alternative is to drain and unload
the derived representation, restore the original, discard partial state
and restart the request. Measure that failure path separately. Keeping both
mappings live leaves duplication unresolved. Measure setup, first use,
later uses and peak memory separately, including any remap or repack.

### Conditional savings

Transfer the earlier dictionary command unions to the [AC-02](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json)
current means of 8.255 and 45.091 s. Assign overlap first to other commands
and then to projections. Price 2,048 padded rows per chunk at the
[fastest observed class rates](../ProjectArithmeticRates/README.md) of
32.55 and 31.37 TOP/s, assuming free packing and all projection overhead
hidden. The short standalone activation stays charged. Long fused
activation is included in its projection command. Attention and every
other stage stay fixed.

| Prompt | Selected work | Transferred seconds | Proxy seconds | Modeled TTFT saving | Required stage cut for 3% TTFT, exclusive |
|---|---|---:|---:|---:|---:|
| 8K | Gate, up, down | 5.400–5.474 | 5.315 | 1.03–1.93% | 4.59% |
| 8K | All seven | 6.675–6.771 | 6.550 | 1.51–2.67% | 3.72% |
| 32K | Gate, up, down | 21.884–22.436 | 21.260 | 1.38–2.61% | 6.19% |
| 32K | All seven | 27.112–27.692 | 26.200 | 2.02–3.31% | 4.99% |

The last column rounds up. The proxy repeats small operands and cannot
establish a hardware limit. Only the inclusive long case
leaves room for a 3% signal. Its 138 ms margin would demand at least
104.8 GB/s of useful copy work for one fully exposed transformation.
The 30% milestone needs another 1.030 or 7.112 s, and 60% needs 4.126 or
23.389 s. No modeled case reaches either milestone.

## Smallest useful physical falsifier

Before any integration, compare the *resident* layouts on the same
unmodified NAX arithmetic with no extra packing inside the timed pair.
Use the [existing operator controls](../ProjectProducers/README.md) for
layers 0, 19, 38 with real weights and seeded BF16 inputs. Time the seven
projection roles as a bundle with identical dispatch boundaries, full and
tail rows 2,048/2,047 and 2,044/2,043. Preserve the 32K combined gate/up
activation. Record the dominant gate/up/down bundle separately without
adding its time again. Warm each arm and time AB, BA, BA, AB through
device completion. Use 3:1 and 15:1 full-to-tail weights on per-shape
medians. Also measure and publish the conversion cost.

Stop at one changed packed word, FP32 product, BF16 epilogue or guard.
Require faster aggregate time in both orders, at least four of six shape
wins including two full shapes, and the seven-role threshold above per
length. Failure even with packing free ends that length. Passing only
justifies checking whether a feasible layout still clears the threshold
after charging its actual costs. Require paired fresh requests, all 64
IDs, active cache bytes, original score including failures, peak, swap,
and fallback checks before any engine claim. No device run is scheduled.

~~~sh
R=Research/ProjectFreshArchitecture
python3 -I -B -S "$R/test_panels.py"
python3 -I -B -S "$R/panels.py"
~~~
