# Isolated 32K layer measurements

Each run used the same prepared logbook input, the same 768 MiB allocator cache setting and the same Metal source digests. A fresh process stopped after six complete layers. The first layer is excluded from the timing median. The two control medians bracket the candidate runs. Percentages use their mean.

| Variant | Median ms per layer | Time saved | MLX active GiB | Active + cached GiB | Highest stage |
|---|---:|---:|---:|---:|---|
| before | 7012.46 | +0.14% | 12.534 | 13.298 | cpuMid |
| memory | 7022.97 | -0.01% | 11.286 | 11.964 | tailDown |
| speed | 7067.80 | -0.64% | 12.534 | 13.300 | cpuMid |
| both with shared weights | 6965.51 | +0.81% | 11.524 | 12.316 | cpuUp |
| speed with shared weights | 7069.39 | -0.67% | 13.185 | 13.981 | cpuMid |
| both | 7022.87 | 0.00% | 11.286 | 12.233 | tailDown |
| after | 7032.66 | -0.14% | 12.534 | 13.338 | cpuMid |

Memory measurements are maxima at stage boundaries across the six layers. Active and combined maxima can occur at different stages. MLX counters omit some native allocations and differ from the sampled process memory in the full-document tests.

The probes stop before inference completes. They cannot establish first-token latency, full-document memory use or output agreement.
