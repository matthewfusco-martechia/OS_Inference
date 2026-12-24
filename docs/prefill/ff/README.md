# Feed-forward work on the AWS M4

**Interim results, 24 December 2026.** The 8K comparison is verified. At 32K the cache audit and first two fresh documents matched the reference outputs. The last two 32K comparisons are pending retrieval and verification. The 32K results are provisional. The selection and timings below refer to the research engine. The packaged app is unchanged.

## Fresh documents

| 8K result | Original | Previous optimized | Selected |
| --- | ---: | ---: | ---: |
| Mean time to first token | 71.80 s | 51.57 s | 51.04 s |
| Highest sampled peak | 9.35 GiB | 11.33 GiB | 8.90 GiB |
| Median generation speed | 11.40 tok/s | 11.38 tok/s | 11.40 tok/s |
| Exact answers | 1/4 | 1/4 | 1/4 |

The candidate cut the original first-token wait by 28.91% and beat the previous optimized version on all four new 8K documents. The extra saving averaged 0.52 seconds and the highest observed peak fell by 2.43 GiB. Reaching 35% would require saving another 4.38 seconds per document. The 8K candidate matched all 1,024 forced predictions, the visible answers and the separate cache audit.

| 32K document | Original | Previous optimized | Selected | Selected peak |
| --- | ---: | ---: | ---: | ---: |
| Dictionary | 382.66 s | 279.79 s | 276.60 s | 10.57 GiB |
| Logbook | 382.74 s | 280.09 s | 273.59 s | 11.33 GiB |

The two 32K documents above matched the reference. All three methods gave the correct dictionary answer and missed the logbook answer. A separate 32K routing audit matched the predictions and active cache. No aggregate 32K decision is reported until the program and routing comparisons are verified.

## What ran

The model was **Qwen3-14B**, with 4-bit affine weights, a 4-bit key/value cache, a 4× YaRN profile and the standard greedy decoder. The measurements apply to first reads of 8,192 and 32,704 prepared tokens on a 24 GiB AWS M4. Every trial used a fresh process, initialized model and empty prompt cache. The timer starts at the prepared input IDs. Download, model startup, reading a file, tokenization and UI latency are outside it. The 32K label leaves room for 64 generated tokens within a 32,768-token screen. The fresh-document runs force 256 predictions and use the extended profile.

Three workstreams covered computation, memory and verification. Every build, direct numerical check, layer profile and model trial ran in a single serialized queue. Control and candidate runs used the same hardware and checkpoint. No reviewed trial used prefix reuse. The runner rejects swap-outs.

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

These are individual screening measurements. The 32K choice traded 0.03 seconds against the fastest screen for 0.57 GiB more headroom. Additional partition settings were screened on the same document. Timings and peaks from the separate routing audit are excluded from both performance tables.

### What the measurements can establish

The cache audit compares digests of the active quantized keys and values across 40 layers, covering 377,487,360 bytes at 8K and 1,507,000,320 bytes at 32K. On each fresh document we compare all 256 forced token IDs, including positions after the first stop. We score the visible response separately. Matching an incorrect answer still counts as an error. We reviewed six of eight planned documents across four synthetic task types. These checks cannot establish general intelligence, production reliability or performance on other checkpoints.

At 8K we report the largest **sampled process memory estimate** across four fresh documents. At 32K each peak is for one document. The estimate includes dirty pages less compressed or swapped pages, plus clean and reclaimable pages, with a correction for wired mapped pages missing from that sum and a floor of total wired bytes. Short spikes may be missed. Whole-machine memory use is outside the measurement. The benchmark preserves numeric counters to allow replay of the peak calculation.

The AWS diagnostics include seven five-layer profiles, staged source digests and numerical checks. They exclude the first layer from timing medians. In the matched six-block profiles with smaller mappings, the interval covering the tail gate and up projections fell from 1,851 to 1,739 ms per layer with pairing. Asynchronous GPU work overlaps the CPU, so this interval cannot be attributed to one kernel. Three alternate BNNS CPU paths ran slower and differed from SGEMM after rounding on every tested shape. We excluded them.

[Research scripts](../../../scripts/first_read/README.md#feed-forward-comparison) · [Prior comparison](../attention2/README.md)
