# Checking the staged projection control before timing

**Pass for these arithmetic checks.** Both signed order cases and all seven synthetic projection roles passed on the M5 Pro. A separate attempt stopped before launch when system swap-ins increased by four pages. That refusal remains in the [aggregate record](observed.json).

## Why check the control again?

[CorrectedDown](../CorrectedDown/README.md) validated the compact projection path with a corrected activation. The planned [two-layer comparison](../RelayService/README.md) also needs an independently checked staged control. Two implementations could share an error in decoding the weights, the order of the reduction, the final cast or the product used by the next layer. Either a changed intermediate in a sampled stripe or a single changed final word stops this control from advancing.

## What ran

The isolated assembly used Metal 4, fast math disabled and the macOS 26.2 target. Eight commands completed. Four packed-header compiles reported an unused constant. The device was an AC-powered M5 Pro with 48 GiB running macOS 27.2. The first registration stopped during verification. A separate 300.034 s stability interval preceded a new registration. Its four admission samples reported 96–99% CPU idle and 0% GPU load. Both system swap counters stayed fixed. The supervisor, wrapper, child and reap checks all returned zero.

The [role fixture](../RelayRoles/README.md) uses 2,048 rows with affine 4-bit weights in groups of 64. Query uses the plain staged entry. Key, value, output, gate, up and down use the local entry. The signed query and key cases check reduction order and cast boundaries. Each ordinary role compares every output to the pinned control. A separate tracing shader observes three 32-column stripes per role, including the first and last. It records weights and FP32 partial sums after every 16 reduction elements. Poisoned storage, duplicate-write detection and finite checks guard the trace. The traced shader must also reproduce all final BF16 outputs of the untouched entry.

| Comparison | Matching values |
| --- | ---: |
| Signed and tie cases | 12,582,912 |
| Full BF16 projection outputs | 106,954,752 |
| Decoded coefficients on the sampled stripes | 4,620,288 |
| FP32 partial sums on the sampled stripes | 591,396,864 |
| Full BF16 outputs across three trace passes | 320,864,256 |
| Frozen activation product feeding down | 35,651,584 |

The largest set of live guarded buffers used 1,120,216,324 bytes. The sampled process estimate peaked at 1,200,702,928 bytes across eleven observations. These measures overlap. Neither establishes the memory needed by a loaded model.

## Scope of the result

The trace adds writes and can alter compiler scheduling. It cannot inspect the untouched shader's private registers or prove intermediate equality on unsampled columns. The three trace passes check the same output positions. They do not triple independent coverage. The 21 ordered hashes commit to the reference slices observed in this run. There was no earlier independent digest set for these slices.

This check used synthetic layers and no documents. There is no speed, attention, task-quality or whole-engine result. The [earlier MLX check](../StockAttention/README.md) used a different stimulus. Next compare the actual two-chunk operands, packed cache and contexts from each layer to MLX. Hold at the first mismatch. Require exact service outputs and a repeatable benefit in both orders including preparation and drain before extending the shape.

## Offline review

Run `python3 -I -B -S check.py` and `python3 -I -B -S test_check.py` here. The reader recomputes geometry, allocation size, ordered commitments and process estimates and rejects changed exits, load, coverage or scope. The five sample columns are elapsed nanoseconds, total resident and wired bytes, then mapped resident and wired bytes. The process estimate is the larger of total wired or total resident plus any excess of mapped wired over mapped resident. Public checks audit the disclosed arithmetic and record identity. Reproduction of the GPU comparison requires the original packed sources and a fresh supervised registration. No private headers, raw streams, executables or user data are included.
