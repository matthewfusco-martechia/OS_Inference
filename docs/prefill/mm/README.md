# Matrix multiplication on the AWS M4

**24 December 2026** · Qwen3-14B · First read with an empty prompt cache

**Keep the previous 8K build. Retest the 32K CPU change before adopting it.** Packing the GPU weights added 0.40 seconds at 8K. Transposing selected CPU inputs saved 2.74 seconds at 32K, about 1% over the previous build. Both experimental builds stayed below 12 GiB of sampled process memory. Both missed the 35–40% reduction in time to first token.

## Fresh documents

Each row covers the same four documents at its input length. The table reports mean time to first token, the highest sampled process memory across the four reads and median generation throughput. The two controls ran again on the same host. The [previous comparison](../ff/README.md) used different documents.

| Input | Build | First token | Less time than original | Peak | Generation |
| --- | --- | ---: | ---: | ---: | ---: |
| 8K | Original | 71.79 s | — | 9.35 GiB | 11.39 tok/s |
| 8K | Previous | **50.95 s** | **29.03%** | 8.90 GiB | 11.40 tok/s |
| 8K | Packed GPU weights | 51.34 s | 28.48% | 8.89 GiB | 11.39 tok/s |
| 32K | Original | 382.72 s | — | 10.58 GiB | 8.88 tok/s |
| 32K | Previous | 274.61 s | 28.25% | 11.54 GiB | 8.88 tok/s |
| 32K | Transposed CPU inputs | **271.88 s** | **28.96%** | 11.36 GiB | 8.87 tok/s |

The best observed 8K build needs another **4.28 seconds** to reach 35% and 7.87 seconds to reach 40%. The 32K candidate needs another **23.11 seconds** and 42.24 seconds respectively. These calculations use unrounded values. The two highlighted builds are separate research configurations. A combined dispatcher has not been tested.

| Input | Document | Original | Previous | Matrix experiment | Time saved vs previous |
| --- | --- | ---: | ---: | ---: | ---: |
| 8K | Dictionary | 71.79 s | 51.11 s | 50.93 s | 0.18 s |
| 8K | Logbook | 71.79 s | 50.76 s | 52.39 s | −1.63 s |
| 8K | Program | 71.79 s | 51.01 s | 50.94 s | 0.08 s |
| 8K | Routing | 71.79 s | 50.91 s | 51.12 s | −0.21 s |
| 32K | Dictionary | 382.69 s | 272.40 s | 272.43 s | −0.02 s |
| 32K | Logbook | 382.74 s | 276.36 s | 272.33 s | 4.03 s |
| 32K | Program | 382.70 s | 273.00 s | 271.06 s | 1.94 s |
| 32K | Routing | 382.76 s | 276.69 s | 271.69 s | 5.00 s |

The CPU change won three of four 32K comparisons and lowered the maximum sampled peak by 0.18 GiB. It used 0.79 GiB more than the original. With only one timing per method per document, the size of the effect is uncertain. The 8K build won two of four. One slower logbook read accounts for most of its average regression. Median generation changed by less than 0.004 tokens per second versus the prior build at either length.

## What stayed the same

Both experimental builds and both previous builds matched the original at **2,048 of 2,048 prediction positions**, including positions forced after a stop token. The eight visible responses also matched. A separate routing audit compared 128 more predictions and the active key/value cache across all 40 layers, covering 377,487,360 bytes at 8K and 1,507,000,320 bytes at 32K. Both cache digests matched the original.

All methods returned **1 of 8** complete responses in the exact requested format. They matched 12 of 21 requested values at each length under the positional scoring rule. The 8K routing answer passed. At 32K the program response computed 40 correctly but included an explanation despite a number-only instruction. Other errors included missing and substituted values. The strict score includes formatting failures. The shared mistakes matter when evaluating a model for deployment. Matching these predictions supports numerical fidelity on these inputs only.

## What we tested

We divided the work into kernel speed, memory scheduling and independent verification. The model kept its 4-bit affine weights, 4-bit KV cache, 4× YaRN profile and greedy decoder. All direct checks, profiles, builds and inference runs shared one exclusive queue on a 24 GiB AWS M4. We retained complete dot products on one device, with no pruning, prompt reuse or reduced arithmetic precision.

- **8K.** The GPU received BF16 weights in contiguous 64-column panels. This included packing time. The CPU kept 5,376 gate and up columns and the original 4,608 × 2,496 down-projection rectangle. The screen took 56.13 seconds initially and 51.19 on a repeat with identical executables and settings. The previous build took 51.02. We carried the packed version forward to measure the best repeat on fresh inputs. We also tried double buffering, preparing weights earlier, and two wider CPU rectangles. None beat the previous build on the screen.
- **32K.** We transposed the activations while widening them to FP32 for Accelerate. Only the first down projection and the paired gate and up products in the three remaining blocks changed. A standalone test of the first down projection fell from 694.62 to 657.92 ms when the inputs were already in place. The transposed build took 271.63 seconds in the full screen versus 272.69 for the previous build, 273.47 with double buffering, 274.65 with GPU packing and 275.99 with a wider CPU split.
- **Rejected layouts.** All three direct GPU read layouts matched the reference output bit for bit. On the 8K down projection they took 479–652 ms compared with 285–299 ms in matched control runs. We excluded them from the document trials. The six-layer profiles also show why isolated timings need confirmation. The 32K CPU variant took 6.99 seconds per layer at the median after excluding the first layer. The two surrounding control profiles took 6.90 and 6.96 seconds.
- **Next experiment.** Repeat the 32K comparison with more documents and alternating method order. Measure CPU and GPU completion times together around the paired gate and up products and the down projection. These intervals occupy about 2.6 seconds per profiled layer, including overlapping work. Separate arithmetic from synchronization before changing another kernel.

## Measurement and replay

The timer starts at the prepared 8,192 or 32,704 token IDs, after model initialization. It excludes file loading, tokenization, app rendering and network time. Each trial starts a new process with an empty prompt cache. The 32K label leaves space for 64 screen tokens in a 32,768-token window. Fresh reads force 256 predictions using the extended profile. Peak memory is the largest sampled process estimate using the [previous method](../ff/README.md#what-the-measurements-can-establish). Brief spikes can be missed. No trial reported swap-outs.

We fixed the [plan digest](plans.sha256) before the fresh comparisons. The archive contains 16 screening runs, six separate cache audits and 24 timed reads. Only the timed reads enter the performance tables. The runner varied method order by document. Two separate verification programs agreed on the measurements and target decisions. Both rejected all nine deliberately altered records in regression tests. The diagnostics cover eight staged builds, 48 CPU layout cases and six layer profiles. No packaged application or default inference behavior changed.

[Replay and build instructions](../../../scripts/first_read/README.md#matrix-multiplication-comparison) · [Builds and settings](plans.json) · [Measurements](trials.json) · [Memory samples](memory.json) · [Full verification](verified.json) · [Independent verification](independent.json) · [Kernel diagnostics](diagnostics.json)
