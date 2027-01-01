# Corrected activation reaches the down projection

**The isolated M5 Pro comparison passed.** All 35,651,584 BF16 products matched the frozen vector implementation. Those same bytes entered down, where all 10,485,760 final positions matched. The service and model still need separate checks.

## What changed

The [earlier projection comparison](../ProjectionControl/README.md) used the same activation on both paths. That activation [disagreed with the frozen reference](../ActivationControl/README.md) at 10,868,729 positions. A [separate explicit BF16 correction](../ActivationCast/README.md) matched the frozen product in isolation. The question here was whether those corrected values would survive the seven-role execution and feed the original down projection. The earlier rejection stands.

Only the observation host was recompiled. The four Metal libraries were unchanged. The host checked gate and up before and after activation, checked both intermediate SiLU planes, checked product rounding on CPU and compared an independently dispatched frozen product with the compact input byte for byte. The same digest was required at down entry. Any changed input, marker, cast, result, guard or process status would hold this path.

## Measured scope

| Compared quantity | Coverage |
| --- | ---: |
| Synthetic rows per role | 2,048 |
| FP32 cumulative values over 96 sampled columns per role | 591,396,864 |
| Cumulative values within down alone | 213,909,504 |
| Decoded coefficient comparisons | 4,620,288 |
| Full final positions across seven projections | 106,954,752 |
| Distinct commands and expected phase markers | 66 and 35 |
| Sampled process peak over eight readings | 1,156,121,968 bytes |
| Peak live Metal buffers including guards | 1,140,466,688 bytes |

The authenticated audit path compared final FP32 and BF16 outputs. The compact path compared the BF16 output and preserved the poison in unused FP32 space. Internal carries were checked on three stripes per role on the audit path. Down stripes began at 0, 3,264 and 5,088. Eight samples can miss short process peaks. Both swap counters stayed constant. The [aggregate](observed.json) records the build and test admission readings and exits.

## Offline reproduction

Run `python3 -I -B -S Research/CorrectedDown/test_check.py -v` from the repository root. [render.py](render.py) derives the exact observation host from the original sources. [check.py](check.py) independently reconstructs command counts, marker order, allocation bounds and expected stream bytes. [aggregate.py](aggregate.py) links these checks to both prior studies. With the retained private streams and the five observed artifact hashes, its replay verified the unmodified output and markers. An early synthetic replay serialized the summary in sorted key order and was correctly rejected. The fixture now uses the actual host field order. No launch was repeated.

The public aggregate cannot establish custody or recover the discarded arrays. The next test isolates attention score and value accumulation, including intermediate carries. Causal masking, normalization, prior cache state, the mixed two-layer workload and both fresh model lengths remain open. Keep the standard reader and MLX fallback. No latency, model accuracy or release claim follows from this test.
