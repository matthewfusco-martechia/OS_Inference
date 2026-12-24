# Feed-forward work on the AWS M4

**24 December 2026.** The selected engine used less than 12 GiB on every fresh document. It shortened the original wait for the first token by **28.9% at 8K** and **28.2% at 32K**. Both missed the 35–40% target. The principal improvement over the preceding optimization was peak memory.

## Fresh documents

Each row covers four new inputs. The timings are paired means. Peak memory is the highest sampled process estimate across the four inputs.

| Input | Method | First token | Peak memory | Median generation speed | Exact answers |
| --- | --- | ---: | ---: | ---: | ---: |
| 8K | Original | 71.80 s | 9.35 GiB | 11.40 tok/s | 1/4 |
| 8K | Previous optimized | 51.57 s | 11.33 GiB | 11.38 tok/s | 1/4 |
| 8K | Selected | **51.04 s** | **8.90 GiB** | 11.40 tok/s | 1/4 |
| 32K | Original | 382.69 s | 10.58 GiB | 8.87 tok/s | 1/4 |
| 32K | Previous optimized | 279.57 s | 15.00 GiB | 8.85 tok/s | 1/4 |
| 32K | Selected | **274.72 s** | **11.37 GiB** | 8.87 tok/s | 1/4 |

The selected configuration was faster than the previous optimization on all eight documents. The incremental savings averaged 0.52 seconds at 8K and 4.84 seconds at 32K. Peak memory dropped by 2.43 and 3.62 GiB respectively. At 32K the selected build still used 0.80 GiB more than the original. Calculations use unrounded values. Four inputs per length give limited evidence about small timing differences.

Reaching 35% would require saving another 4.38 seconds at 8K and 25.97 seconds at 32K. Reaching 40% would require another 7.97 and 45.11 seconds.

| 32K document | Original | Previous optimized | Selected | Selected peak |
| --- | ---: | ---: | ---: | ---: |
| Dictionary | 382.66 s | 279.79 s | 276.60 s | 10.57 GiB |
| Logbook | 382.74 s | 280.09 s | 273.59 s | 11.33 GiB |
| Program | 382.68 s | 278.92 s | 273.66 s | 11.37 GiB |
| Routing | 382.69 s | 279.45 s | 275.03 s | 11.26 GiB |

The independent replay verified all 44 measurements including screens and separate audits. The selected build matched the original on **2,048 of 2,048** forced predictions, all visible answers and both active-cache digests. All three methods gave exact answers on the two dictionary tasks alone. They each returned 16 of 21 requested values in the right positions at 8K and 14 of 21 at 32K. These results support fidelity on this test set and also show the limits of the model on the other tasks.

## What ran

The model was **Qwen3-14B**, with 4-bit affine weights, a 4-bit key/value cache, a 4× YaRN profile and the standard greedy decoder. The measurements apply to first reads of 8,192 and 32,704 prepared tokens on a 24 GiB AWS M4. Every trial used a fresh process, initialized model and empty prompt cache. The timer starts at the prepared input IDs. Download, model startup, reading a file, tokenization and UI latency are outside it. The 32K label leaves room for 64 generated tokens within a 32,768-token screen. The fresh-document runs force 256 predictions and use the extended profile.

Three workstreams covered computation, memory and verification. Every build, direct numerical check, layer profile and model trial ran in a single serialized queue. Control and candidate runs used the same hardware and checkpoint. No sampled trial used prefix reuse. The runner rejects swap-outs.

### What changed

- **Feed-forward work.** The CPU and GPU still compute complete dot products. The 8K choice keeps separate gate and up products. It moves the CPU boundary to 5,376 of 17,408 columns for each and uses a 4,608 × 2,496 CPU rectangle in the down projection. The 32K choice combines gate and up for the final three blocks of each full layer. Its Metal kernel packs both sets of weights at once, and the activation reads the paired results directly.
- **Mapped weights.** The prompt reader wraps the read-only file pages that contain each tensor. It checks each address and byte count. This reduces how much of each weight file a GPU operation needs to pin at once. The native decoder retains its whole-file buffers. None of these changes reduce the checkpoint size.
- **Temporary allocations.** The 32K path releases large intermediates after their last use, completes the residual addition earlier and postpones preparation of the first down-projection weights. Both lengths limit MLX’s temporary buffer cache for the final prompt token and release idle buffers before native decoding. That cleanup time is included.
- **Scope.** Both candidates are isolated research builds. The work does not change the packaged app, production defaults, model parameters or generation precision.

### How we selected the candidates

We used one logbook screen per length for tuning. Each variant had to match all 64 original predictions and the visible answer. We chose both configurations before running fresh documents and recorded the [plan digest](plans.sha256). The 8K screen’s original was unusually slow at 81.98 seconds. Its apparent 38.0% improvement did not hold up across new inputs.

| Configuration | 8K first token | 8K peak | 32K first token | 32K peak |
| --- | ---: | ---: | ---: | ---: |
| Original | 81.98 s | 9.35 GiB | 382.71 s | 10.54 GiB |
| Previous optimized | 52.08 s | 10.71 GiB | 286.62 s | 13.32 GiB |
| Paired projections, initial settings | 54.10 s | 10.60 GiB | 277.53 s | 12.54 GiB |
| Three-panel attention output | 59.57 s | 10.73 GiB | — | — |
| Smaller weight mappings with six blocks | — | — | 273.79 s | 11.89 GiB |
| Smaller mappings and cleanup with six blocks | — | — | 275.63 s | 11.46 GiB |
| Selected configuration | 50.81 s | 8.89 GiB | 273.82 s | 11.32 GiB |

These are individual screening measurements. The 32K choice traded 0.03 seconds against the fastest screen for 0.57 GiB more headroom. The [complete records](trials.json) include the remaining partition settings. Timings and peaks from the separate routing audit are excluded from both performance tables.

### What the measurements can establish

The cache audit compares digests of the active quantized keys and values across 40 layers, covering 377,487,360 bytes at 8K and 1,507,000,320 bytes at 32K. On each fresh document we compare all 256 forced token IDs, including positions after the first stop. We score the visible response separately. Matching an incorrect answer still counts as an error. Eight synthetic tasks cannot establish general intelligence, production reliability, or performance on other checkpoints.

We report the largest **sampled process memory estimate** across each group of four fresh documents. It includes dirty pages less compressed or swapped pages, plus clean and reclaimable pages, with a correction for wired mapped pages missing from that sum and a floor of total wired bytes. Short spikes may be missed. Whole-machine memory use is outside the measurement. The [numeric counters](memory.json) allow the peak calculation to be replayed.

The [diagnostics](diagnostics.json) include seven five-layer profiles, staged source digests and numerical checks. They exclude the first layer from timing medians. In the matched six-block profiles with smaller mappings, the interval covering the tail gate and up projections fell from 1,851 to 1,739 ms per layer with pairing. Asynchronous GPU work overlaps the CPU, so this interval cannot be attributed to one kernel. Three alternate BNNS CPU paths ran slower and differed from SGEMM after rounding on every tested shape. We excluded them.

[Plans and executable hashes](plans.json) · [Independent summary](verified.json) · [Replay instructions and build schedule](../../../scripts/first_read/README.md#feed-forward-comparison) · [Prior comparison](../attention2/README.md)
