# First query stripe address audit

The [failed comparison](../RelayOutcome/README.md) stops at the first byte of the **narrow reference prefix**. The host has already dispatched the full-width reference and checked its final conversion. It has not yet compared that full-width result with the narrow result. The full-width prefix branch was disabled. The observed control byte `80` came from the narrow prefix buffer. Neither its complete FP32 word nor the relay's complete word survives. Keep RelayPanel retired. This audit makes no device or timing claim.

## What the source establishes

[The generator](../RelayRoles/control.py) emits a reference with exactly the same fragment header as the registered [capture](../../Review/Research/ProjectMatrixParity/capture.metal) once a trailing blank line is restored. Recombining that header with the original capture kernel reproduces the SHA-256 in [QueryTile](../QueryTile/tile.py). Both calls initialize two FP32 vectors to positive zero and invoke the same fragment with B transposed. The role build uses offline Metal 4.0 with `-fno-fast-math`. Capture uses runtime Metal 4.0 with default math settings. Source agreement cannot determine how either compiler lowered the operation.

The [host](../RelayRoles/roles.mm) binds five buffers at slots 0 through 4, then 16 bytes of shape at 5. The stripe uses M 2048, N 32, K 5120, prefix enabled, zero column offset and a 256-byte guard before each payload. The grid has one group across and 128 down. The original capture instead uses one packed allocation with A at byte 0 and B at byte 512. The first tile's operand values agree after translating those different physical layouts.

* The audit interprets the actual lane expressions for 32 lanes × 8 elements. It checks all 768 BF16 inputs against the packed fixture by independently expanding weights from the wide flat index. All 512 first-tile output coordinates have one owner.
* For the intended matrix product, coordinate (0,0) uses columns 0 through 15 of **row zero of both inputs**. Lanes 0, 1, 8 and 9 supply those words. At panel zero the two addresses reduce to `0 * K + 0 + k`. Changing only the row stride cannot alter these addresses. The first scatter is lane 0, component 0, first half, at index zero for any valid destination pitch.
* The pinned affine scatter tiles 320 panels × 128 groups. Each block starts at `panel * 65536 + group * 512`. The audit checks contiguous disjoint intervals covering 20,971,520 words, or 83,886,080 bytes per prefix buffer. That matches the host allocation. No subsequent logical store can overwrite its first word. This proves address coverage only, without simulating the remaining arithmetic.
* The expected FP32 word is `0x3d8723a0`. The [separate packed capture](../QueryTile/README.md) matched all 512 values under its own conditions. The role's actual device inputs, lane routing, compilation and stored FP32 words remain unresolved.

## Remaining diagnostic boundary

The smallest reference-only comparison uses the unchanged generated entry point with one 16 × 32 group, prefix enabled and identical logical first-panel values. Compare all 512 signed first-panel words. Hold the compiler and flags fixed while comparing K 16 and K 5120. Hold K fixed when changing just the math option in the same compiler. Cross both settings if they interact. Compare the tightly packed K 16 reference under runtime defaults with the registered capture to check the adapter itself. Preserve original guards, independent observations and one exclusive supervisor. No old ticket or candidate dispatch is needed.

The existing entry point derives both stride and panel count from K. A K-dependent difference alone cannot separate pitch effects from loop count or compiler lowering. A difference between an offline library and a runtime compile alone cannot identify a specific flag. No such comparison is enrolled or executed here.

## Reproduce

From this folder, use Python 3.10 or later with `python3 -I -B -S audit.py` and `python3 -I -B -S test_audit.py -v`. The tests change only strings or bytes in memory. They exercise incorrect input pitch, panel step, output overlap, packed offset, lane map, host binding, fixture corruption and unsigned overflow. No Metal toolchain, model, private capture or build output is required.
