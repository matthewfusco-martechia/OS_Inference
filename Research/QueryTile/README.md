# All 512 isolated query results matched on the M5 Pro

**Pass for the isolated helper. Keep RelayPanel retired.** The [earlier full-width test](../RelayOutcome/README.md) retained one differing byte per side. On the same synthetic first panel, the [packed-input helper](../../Review/Research/ProjectMatrixParity/capture.metal) now matches the exact FP32 oracle at every position. The prior large-stripe mismatch remains unresolved. This study did not measure model speed or quality.

## Device observation

We tested whether the first numerical discrepancy persists when the registered helper reads the reconstructed BF16 operands directly. Acceptance required a complete guarded observation and bitwise agreement on all 512 outputs, including signs. The [public record](observed.json) contains redacted observations, digests and decisions. The original [input reconstruction](tile.py) remains a separate offline record.

While the model pilot was blocked, an independent rehearsal used a separate socket for ready and completion acknowledgments. The first compiler request then stopped on a change in swap counters before compilation. Both outer processes exited 1. The terminal counters were unavailable, so the size and direction of that change remain unknown. A subsequent five-minute observation recorded zero changes across 61 readings. A new registration checked counters earlier and recorded them separately during verification, preparation and dispatch. It kept all prior guards and closed the refused slot.

The build and single-panel observation ran separately through one exclusive queue on an AC-powered M5 Pro with 48 GiB and Xcode 27.2. The [original host](../../Review/Research/ProjectMatrixParity/capture.mm) gained socket barriers around its unchanged compute block. The input was complete before the startup measurement. The final measurement followed the guarded output write while the buffers were still alive. Each stage had four load checks and unchanged swap counters. Child, reap, supervisor and wrapper statuses were zero. Independent private replay verified the chain and lock release.

| Observation | Seconds after start | Estimated process bytes |
| --- | ---: | ---: |
| Ready | 0.329813 | 1,917,336 |
| Intermediate | 1.047163 | 8,340,032 |
| Output held | 1.426111 | 68,534,896 |

The largest sample gap including startup and verified child exit was 0.720435 seconds. The 65.36 MiB sample high covers only this helper. Barrier and guard intervals have no performance interpretation. Each public row stores microseconds from launch, process resident and wired bytes, then mapped-file resident and wired bytes. A reported zero is distinct from a missing counter.

## Where the wait occurs

[AC-02](../../Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json) measured four fresh zero-reuse requests per arm and length on the M5 Pro with AC power and Qwen3-14B affine4. Mean prepared-ID to first-ID wait fell from 10.3205 to 8.2546 seconds at 8,192 inputs and from 54.2555 to 45.0913 at 32,704. These means include errors. The [forced response clocks](../../Review/Research/ProjectCorrectLatency/README.md) do not establish time to a correct natural stop.

The **separate** [8K](../../Review/docs/prefill/project-cycle/evidence/tail-8192/verified.json) and [32K](../../Review/docs/prefill/project-cycle/evidence/tail-32704/verified.json) AC dictionary profiles each matched 64 predictions against one clean run. The largest group was projections at both lengths. The largest single stage changed from gate/up to attention.

| Measured seconds | 8,192 | 32,704 |
|---|---:|---:|
| Clean / instrumented first ID | 8.395 / 8.647 | 46.975 / 44.965 |
| Seven projections | 6.992–7.092 | 27.036–27.614 |
| Gate/up | 3.777–3.825 | 14.578–14.941 |
| Feed-forward including activation and down | 5.787–5.865 | 21.823–22.373 |
| Causal attention | 1.122–1.123 | 15.718–16.066 |
| Projection and attention union | 8.114–8.214 | 42.753–43.680 |

[split.py](split.py) checks command geometry, stage sums and coverage against both summaries. It merges GPU intervals for layers 0–38 in integer nanoseconds. The lower endpoint removes any overlap with unselected commands. The upper endpoint includes shared time once. Projections span 80.86–82.03% and 60.13–61.41% of instrumented wait. Rows overlap. The long gate/up command includes activation, while the short route dispatches activation separately. Command windows include stalls and exclude the final singleton. These shares neither measure arithmetic utilization nor partition AC-02. See [the original accounting](../../Review/Research/ProjectAmdahl/README.md).

## Which result exists?

| Source | First output, row 0 and column 0 | Full 16×32 tile |
|---|---|---|
| Scalar FP32 oracle | `0x3d8723a0` | Reconstructed |
| [Role control adapter](../RelayRoles/control.py) | Low byte `80` | Missing |
| [Relay diagnostic](../RelayWitness/source.py) | Low byte `a0` | Missing |
| [Original packed-input helper capture](../../Review/Research/ProjectMatrixParity/capture.metal) | `0x3d8723a0` | 512/512 exact |

The scalar and isolated helper agree with the earlier relay low byte. Both earlier full words remain unknown. Input and coefficient rounding precede accumulation. For every output the products are integers in units of 2⁻²³ and their absolute sum is at most 1,252,631 units, below 2²⁴. Every subtotal is exactly representable in FP32. No final sum is zero. Ordinary FP32 reassociation alone cannot explain the disagreement. Actual operand delivery and internal hardware precision remain open.

[tile.py](tile.py) preserves the [fixture](../RelayRoles/fixture.hpp) seed, 5,120-element row pitch, G64 group indices and low-nibble-first decoding. The first 16 input rows and 32 output channels use K positions 0–15 only. `original_tile()` returns 1,536 little-endian bytes of BF16 A[16,16] then B[32,16]. `scalar(raw)` returns 2,048 little-endian bytes of row-major FP32 A × Bᵀ and the bound. SHA-256 pins are

* Input `a601ba8d687c187779b9f603b0caaacd67e1a2cce864ad8093e2bdf4fe673089`
* Scalar output `98908b422262da831a62e32a526d83c6fb2bbde9a6f7e598d1851029f4112fa3`

The original helper loads prepacked BF16 words, with no affine expansion or full-width indexing. Its shader is reconstructed in memory against the [registered digest](../../Review/Research/ProjectMatrixParity/trial.py). The [host build](../../Review/Research/ProjectMatrixParity/build.sh) uses C++20 and -O3 for the capture executable. Its runtime Metal 4.0 compile leaves math mode unspecified. The [role adapter](../RelayRoles/README.md) used offline Metal 4.0 with -fno-fast-math. Host optimization flags do not establish identical shader lowering.

## Offline checks and handoff

Run in this folder with Python 3.10 or later.

~~~sh
python3 -I -B -S tile.py
python3 -I -B -S split.py
python3 -I -B -S observation.py
python3 -I -B -S -m unittest discover -s .
~~~

Eleven checks passed. [Public replay](observation.py) reconstructs the input and reference, checks the observed full-block digest, and validates the reported memory coverage, refusal and exits. Private process logs and binary provenance stay outside the public repository.

The isolated helper removes full-width addressing, repeated K16 updates and packed-weight expansion. Next examine the adapter’s operand loads, stores and compiler settings independently. Keep the earlier failure intact and the original performance comparison closed.
