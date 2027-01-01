# Exact query reference at K 16 and 5120

Disabled, synthetic and source-only. One 32-thread group runs the unchanged [reference kernel](../RelayRoles/control.py) with M 16 and N 32. The question is whether the same first panel and every later FP32 carry agree with the scalar oracle. Changing K changes row stride and update count together. The [historical stripe](../RelayOutcome/README.md) used 128 groups, a larger prefix stride and other dispatches. This isolated test cannot recover the missing historical words or qualify a candidate, model or timing result.

| K | Panels | FP32 words | Stdout bytes | Guarded buffer bytes | Expected stdout SHA-256 |
|---:|---:|---:|---:|---:|---|
| 16 | 1 | 512 | 2,048 | 9,216 | `98908b422262da831a62e32a526d83c6fb2bbde9a6f7e598d1851029f4112fa3` |
| 5120 | 320 | 163,840 | 655,360 | 1,152,512 | `5829e10dbb0c78101040e8794154bf93e3bd27f30e4d46b027369078ebdfe368` |

## Inputs and exactness

[reference.py](reference.py) exposes `fixture(k)` returning packed stdin and expected stdout separately. Both inputs are the same 1,536 bytes from [QueryTile](../QueryTile/tile.py), SHA-256 `a601ba8d687c187779b9f603b0caaacd67e1a2cce864ad8093e2bdf4fe673089`. Keep the oracle outside the child. The host regenerates [query seed 1](../RelayRoles/fixture.hpp) at stride 5120 and checks every first-panel byte. At K 5120 it also checks the complete activation and weight buffer digests. All inputs and guards are rechecked after the dispatch and final acknowledgment.

[oracle.py](oracle.py) reconstructs BF16 operands in integer units of 2⁻⁷ and 2⁻¹⁶. For each K16 update the absolute incoming carry plus absolute products bounds every possible subtotal in units of 2⁻²³. Ten bounds exceed 2²⁴ at row 13, column 15. Dividing by the power of two common to the terms and incoming carry brings each bound within 24 bits. No completed carry is zero. This proves exact representability under ordinary FP32 addition and multiplication. Device behavior remains unmeasured.

## Build identity

`sources()` returns the complete capture.mm and control.metal bytes in memory. The [template](host.mm.in) reuses the pinned host buffer, binding and dispatch code. Only the reference pipeline is loaded. Use the [original offline settings](../RelayRoles/README.md) under separately supervised build authorization. Retain toolchain, SDK, flags, command, environment, log, object, library and executable hashes and actual exits.

| Source | SHA-256 |
|---|---|
| capture.mm | `2cade012aff62a84fa83c8b9b0e5c91bc61a20ed3494957fb5861b562b69db4f` |
| control.metal | `cc1e2062cdc18272974f6470f3ce9cb6decb481cd655f248d65b2638ccbc8dca` |

Use Metal 4.0 with `-std=metal4.0 -fno-fast-math` and an isolated module cache. Link control.air into control.metallib. The host uses clang++ with `-O2 -std=c++20 -fobjc-arc -Wall -Wextra -Werror -framework Foundation -framework Metal`. Reuse the same enrolled executable and library for both widths.

## Observation and scoring

One independently authorized shape per request. Arguments are the decimal K and `--barrier`. Use the original exclusive supervisor with all existing load, supply, swap, memory, cancellation and containment guards. Use sealed control.metallib in the working directory and separate private regular files for stdin, stdout and stderr. Set the exact output limit for the requested K. A pipe without a concurrent reader can block the wider write before D.

Use the inherited stream socket named by `OS_QUERY_TILE_FD`. Require R within one second, verified startup before G, continuous sampling with gaps ≤1.5 seconds, D after flush and validation, verified final measurement before E, then EOF, zero exit, reap and containment within one second of E. Preserve the 20-second child limit. Verify file identities, exact byte counts, empty stderr and all exits independently. An incomplete observation earns no arithmetic credit.

Keep the full raw block and call `arithmetic(k, raw, ideal)` separately. Each little-endian word has index `panel * 512 + row * 32 + column`. Persist the count and first differing zero-based panel, K start, row, column and both full bit patterns. Stop on any mismatch or custody failure. Before K 5120, verify the K 16 ticket, argv, binary, library, output and exits independently, then call `require_previous(5120, previous, verified_sha)` with the verified K 16 output digest. This sequence check grants no launch authority.

## Offline reproduction

From the repository root run `python3 -I -B -S -m unittest discover -v -s Research/ReferenceControl`. Thirteen tests cover source drift, barrier order, every operand, all carries in reversed inner-product order, malformed or truncated blocks, panel swaps, final-word changes, nonfinite values and failed prerequisites. No build, launcher or device record is included.
