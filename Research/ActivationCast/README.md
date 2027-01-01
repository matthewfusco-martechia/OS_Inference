# Explicit BF16 rounding restores the frozen activation output

The M5 Pro produced **zero differing products out of 35,651,584** after a change to one scalar activation kernel. The [previous comparison](../ActivationControl/README.md) had 10,868,729 differences on the same gate and up projections. The earlier path remains retired. This result qualifies the isolated arithmetic on this fixture. It leaves application behavior, model answers, memory with a model loaded and first-token latency open.

## Test and result

The [new scalar kernel](cast37.metal) explicitly rounds the exponential result, denominator, reciprocal, sigmoid, SiLU and final product to BF16. The earlier kernel kept more arithmetic in FP32. The acceptance rule required matching input and frozen-product digests, zero product errors, an independent check of intermediate SiLU words, unchanged inputs, finite outputs, valid guards and clean process exits. A mismatch stops the path before timing.

The only host change redirects the scalar activation entry to a separate library. Both projection inputs and the original frozen vector library retained their prior identities. The CPU hypothesis predicted `0xbd6c` at the earlier failure, gate `0x3e4e` and up `0xbf06`. The entire new product plane matched the original frozen plane bit for bit. Floating-point values can differ inside a network without changing its eventual answer. Only model tests can measure that effect.

| Observation | Original | Explicit BF16 |
| --- | ---: | ---: |
| Product differences against the frozen expression | 10,868,729 | 0 |
| Repeated gates with inconsistent SiLU | 0 | 0 |
| Final multiplication and cast errors | 0 | 0 |
| Nonfinite positions | 0 | 0 |
| Distinct gate encodings observed | 4,657 | 4,657 |

The [paired replay](compare.py) also checked each retained gate count and up example. SiLU changed for 841 gate words representing 11,739,595 positions. Some changes disappeared on multiplication and rounding, so the count of changed products is smaller. The new SiLU agreed with two independent scalar calculations at every represented gate. The old FP32 hypothesis remains a separate measurement. Agreement establishes this output on the tested data. Intermediate types inside the frozen kernel were not observed directly.

The host saw every product. The retained packets contain a count and a single example of the up operand per gate, a first discrepancy when present, and five digests. The full tensor values cannot be reconstructed from those packets.

## Scope and reproducibility

The 48 GiB M5 Pro used external power. CPU idle was 98–100% and GPU utilization was 0% at comparison admission. Swap counters stayed fixed. Five process estimates peaked at 794,952,856 bytes. Guarded buffers peaked at 727,519,744 bytes. These readings describe a small diagnostic and can miss transient allocations. The two runs were not a speed or memory comparison. [Recorded settings and evidence](observed.json) include the separate build and process outcomes. Metal 4.0, deployment target 26.2 and fast math disabled were retained. The live MLX JIT uses a different language version on this host.

From the repository root run the nine file-only tests with Python 3.11 or later.

```sh
python3 -I -B -S Research/ActivationCast/test_compare.py -v
```

The tests include all 65,280 finite BF16 gate encodings with a unit up operand using two CPU implementations. The physical result covers only the represented encodings. The host source can be reconstructed in memory with `source()`. The function `replay(before, now)` consumes the original private binary packets, verifies the old failure and checks the corrected result. No checkpoint or private packet is included.

The next test carries the corrected products into the down projection and rechecks all seven roles. Attention, live MLX comparisons, active cache state, natural completion and fresh-document timing remain separate gates. The standard implementation and fallback are unchanged.
