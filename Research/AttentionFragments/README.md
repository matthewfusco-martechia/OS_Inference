# Precision of the attention products on M5 Pro

## Decision

**Reject both paths for timing.** The precision setting changed the captured output but failed exact arithmetic.

This study follows the [corrected projections](../CorrectedDown/README.md). It isolates the two products used by [RelayService](../RelayService/README.md) on synthetic values. The public helpers, engine, app and fallback remain unchanged.

| Mismatched words | Compared | Existing descriptor | Scoped precision change |
| --- | ---: | ---: | ---: |
| Q × Kᵀ cumulative FP32 | 65,536 | 0 | 0 |
| P × V cumulative FP32 | 65,536 | 63,429 | 64,500 |
| Final BF16 output | 32,768 | 3,402 | 32,204 |
| Unselected sentinel | 294,912 | 0 | 0 |

On the original path the first mismatched P × V value was at head 0, row 2, column 0, panel 0. The first final mismatch was at head 4, row 1, column 4. Its BF16 word was 15880 instead of 15879. No timing, accuracy or model memory credit follows from either result.

## Why the original failed

The observed bytes agree exactly with truncating each positive probability to 11 significant bits before multiplying. We checked this in both directions.

1. Recover 16 effective coefficients for each of 512 panels by subtracting the preceding cumulative result and solving against the first 16 output columns of V. Use exact rational elimination and require the remaining 112 columns to agree. All 8,192 coefficients, including 4,231 distinct input values, fit this rule. Of those coefficients 2,989 changed.
2. Starting from the input alone, compute the truncated product, remaining accumulations and final cast. The resulting 1,179,648 bytes match the recorded digest. Rounding to nearest even at 11 significant bits instead disagrees with the capture on 60,578 FP32 and 4,365 BF16 words.

## What changed under stricter precision

The correction fails a simpler check. The first row of P selects only value row 0. At head 0, row 0, column 16, the correct FP32 carry is 0.90625. The device returned −0.16474151611328125. For the first two rows of every tested head on both panels, the first 16 columns of each 32-column block agree and the next 16 differ. In total, 24,311 intermediate values have opposite signs. This motivates checking how each descriptor assigns tensor elements to GPU lanes. An operand layout change is still a hypothesis.

The acceptance target remains the full, untruncated result. Model behavior is unknown.

## Test boundary

The executable was byte-identical in both runs. The control uses the original 16 × 32 × 16 helper including its relaxed descriptor. The correction turns off relaxed precision only for the first overload with FP32 left operand, BF16 right operand, FP32 carry and no transposition. The Q × Kᵀ calls, second overload and argument layout are unchanged. Both use the same Metal 4.0 compiler settings, minimum macOS 26.2, fast math disabled, and an isolated observer with input, output and buffer checks.

Each of heads 0, 4, 5 and 39 has 64 query rows and 32 key rows, with a head dimension of 128. Integer division of the query head by five selects KV heads 0, 0, 1 and 7. Two independent CPU implementations construct identical inputs and reference bytes. The values are dyadic. Integer numerators for both products and all cumulative results fit in 24 bits. Exact equality includes signed zero and every unselected sentinel.

The supplied P has zeros, unit values and short binary fractions. It is independent of Q × Kᵀ. The fixture exercises neither softmax nor the causal mask, compressed-cache expansion, cross-chunk history, model outputs or private state. Intermediate stores may affect compiler choices. Retire the descriptor-only approach. Check actual cooperative tensor coordinates on each descriptor. Require correct accumulation on real softmax values before considering a replacement.

## Admission and reproduction

An earlier registration stopped when the system swap counters had changed. It created no ticket or child. The next reading showed four additional swap-ins and zero additional swap-outs. The precise counter values at refusal were unavailable. Separate admission histories bind the original build, the later capture and the corrected build and capture. All completed builds and captures had zero change in both counters. Each used the same exclusive M5 Pro queue on AC power with 48 GiB installed. Both runs reached the same sampled process peak of 69,763,672 bytes. These small buffers cannot predict model residency.

Run from this directory with the Python standard library.

```sh
python3 -I -B -S -m unittest discover -s .
python3 -I -B -S aggregate.py
```

[Observed summaries](observed.json) bind the source, compiler outputs, sample offsets, process memory, exit codes, event order and numerical decisions. The offline checks regenerate synthetic inputs, reference arithmetic, source and the recorded control signature. The candidate's aggregate mismatch is preserved. A raw check of that result requires its private stream. The optional `aggregate.replay` function requires the original private stream, stimulus, executable and library bytes. No hardware run is started. Private captures, logs, binaries and machine-specific registration data stay outside the repository.
