# M5 Pro reference mismatch at K16

**Reject the offline reference as a correctness control.** The [packed helper](../QueryTile/README.md) produced all 512 expected FP32 words. The [row-major control](../ReferenceControl/README.md) produced 512 different words for the same synthetic BF16 inputs. The discrepancy already occurs at one 16 × 32 tile, one K16 update, with no weight expansion in the kernel. Leave K5120 and all mixed timing closed. The production reader and MLX fallback remain unchanged.

## What the device returned

| Check | Result |
|---|---|
| Hypothesis | Row-major addressing preserves every intermediate FP32 bit and final BF16 cast |
| Hardware | M5 Pro, 48 GiB, AC, 32 threads, one SIMD group |
| Build | Offline Metal 4.0, `-fno-fast-math`, library identical to the earlier role study |
| First difference | Panel 0, row 0, column 0. Received `3cf9af80`, expected `3d8723a0` |
| Raw result | 2,048 bytes, all finite, 231 sign reversals, zero values shared with the expected tile |
| Output SHA-256 | `2a033a822c2fe00118ffae66de99baea0062ae11772c12dd0298829442aeba6b` |
| Memory samples | 2,539,928 bytes at startup and 67,289,688 bytes after dispatch. These samples describe this small host only |
| Process and verdict | Child, reap, supervisor and wrapper returned 0. Independent arithmetic verifier returned 1 |

The host checked every staged input, buffer guards, the final FP32 copy and BF16 casts. These internal consistency checks can pass when the product itself is wrong. The [redacted record](observed.json) preserves the separate arithmetic verdict, sampling, exits and earlier interruptions. Both system swap counters stayed unchanged across the completed observation.

Two compiler admissions stopped before launch because GPU load exceeded 15%. The first recorded no exact percentage. The other recorded 41%. The successful builds used the original exclusive supervisor. An earlier reference process then received SIGXFSZ under a process-wide 2,048-byte file-size limit, with zero stdout bytes. It has no final sample, terminal swap reading or arithmetic result. A separately registered observation enforced the bound on the single fixed-size output write and descriptor instead. All original machine safeguards stayed in force.

## Exact reconstruction

The [offline replay](diagnose.py) uses integers in units of 2⁻²³. For each output row `r` and column `c`, the following eight-term dot product reproduces the entire **failed** output digest.

```text
J = [0, 1, 4, 5, 8, 9, 12, 13]
A' = A[r % 8, J + 2 * ((r // 8) % 2)]
B' = B[c % 8 + 8 * (c // 16), J + 2 * ((c // 8) % 2)]
observed[r,c] = dot(A', B')
```

The reconstructed product uses only the first eight rows of A and first 16 rows of B. Its exact rational rank is 8. The correct product has rank 16. The two diagonal parts at (0, 0) and (8, 8) sum to the expected first entry, `(255678 + 297852) / 8388608`. All 128 such pairs recover the corresponding top-left entries. This cannot repair the missing rows. No output permutation or ordinary FP32 addition order explains the result.

This formula fits one observed fixture. It does not prove which values the hardware loaded. The [previous larger stripe](../RelayOutcome/README.md) retained only the first differing byte from each side. Its 80/a0 bytes are consistent with these low bytes. The unavailable words remain unknown, and RelayPanel stays retired.

## Next decision

The compiled intermediate representation targets macOS 26.0 and calls destination-only cooperative tensor element accessors. In the local SDK, `MPPTensorOpsAvailability.h` and `MPPTensorOpsMatMul2dImpl.h` switch to operand-aware accessors at deployment target 26.2. The helper assumes fixed cooperative fragment ordering. It remains possible that runtime and offline compiles select different layouts.

Test only the minimum deployment target at K16. Retain the host executable, shader bytes, flags governing math, inputs, output checks and thresholds. Require changed accessor evidence before dispatch. A repeat of the failed digest, any other mismatch or incomplete evidence blocks expansion. Even an exact isolated result cannot validate the retired design, wider projections, model quality or speed.

From the repository root run `python3 -I -B -S Research/ReferenceSplit/diagnose.py` and `python3 -I -B -S -m unittest discover -s Research/ReferenceSplit`. The eight tests exercise the independent addressing formula, rank, pair recovery, absence of discarded rows, failed predecessor eligibility, receipt changes and malformed output. The replay checks public consistency and reconstructs the digest. The original binary capture and process evidence stay private.
