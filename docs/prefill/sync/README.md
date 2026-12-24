# CPU and GPU synchronization on the AWS M4

**Screening results only · 24 December 2026**

We tested eight ways to overlap work on Qwen3-14B. The best 8K candidate combined CPU and GPU results in one pass. The best 32K candidate prepared the next query input while the current products ran. Both fell short of the 35–40% target on the screening documents. We are keeping the previous research settings until the fresh-document measurements and cache comparisons are available.

| Input | Original | Previous | Selected | Reduction vs original | Saved vs previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 tokens | 71.773 s | 51.088 s | 50.652 s | 29.43% | 0.44 s |
| 32,704 tokens | 382.761 s | 273.122 s | 271.439 s | 29.08% | 1.68 s |

These numbers come from one screening read per configuration. Timings begin at prepared token IDs, with the model initialized and prompt cache empty. Each candidate was compared with its original control. All eight reproduced the 64 predictions for their screening input, including the same incorrect 32K answer. A match does not guarantee a correct answer.

The frozen plan selects `daysyncsb-attnrectc-1472` and `daysyncq-attnclip-768`. The follow-up compares these two builds against the original and previous builds on four new inputs per length. It includes a separate cache audit and two independent result checks. Final measurements, peak estimates on fresh inputs and verification status remain pending. No application defaults changed.

## Which changes helped on the screening document?

We timed one logbook document per length to choose the two candidates. Every candidate matched all 64 reference predictions and the visible answer at its length and recorded a peak below 12 GiB. We fixed the [selection rule](../../../scripts/first_read/sync_select.py) before the last screen. It picks the lowest time among eligible experiments at each length. All configurations kept the previous CPU column counts, GPU kernels for matrix products and numerical precision. A separate comparison on fresh documents measures the effect against the previous build.

| Input | Change from previous build | First token | Peak |
| --- | --- | ---: | ---: |
| 8K | Previous build | 51.09 s | 8.89 GiB |
| 8K | Submit GPU work before CPU waits and combine results early | 62.22 s | 8.89 GiB |
| 8K | **Combine results early with previous CPU waits** | **50.65 s** | **8.90 GiB** |
| 32K | Previous build | 273.12 s | 11.16 GiB |
| 32K | **Prepare the next query input and defer waiting for joins** | **271.44 s** | **11.37 GiB** |
| 32K | Same query change plus earlier attention submissions | 278.78 s | 11.37 GiB |
| 32K | Queue the next feed-forward pair during the current CPU down projection | 279.06 s | 11.38 GiB |
| 32K | Delay the next GPU pair until the current residual is queued | 271.55 s | 11.23 GiB |
| 32K | Combine query scheduling and early feed-forward submission | 274.98 s | 10.59 GiB |
| 32K | Also move waits in the first attention stripes | 280.42 s | 11.37 GiB |

The two fastest 32K candidates finished only 0.11 seconds apart. The combined query and early feed-forward schedule had the lowest 32K screen peak among the new builds. It did not qualify for the fresh-document comparison under our time-based selection rule. These single measurements are sensitive to startup and run order.

### What the timing probes tell us

At 8K we combined the CPU rectangle and GPU outputs directly into their final BF16 positions for the query, output and down projections. Both implementations passed the direct join checks. The isolated gate and up products also matched in FP32 and BF16. The GPU work remaining after the CPU products took 0.011–0.012 milliseconds in the isolated checks. These timings describe one pair of synthetic products. They cannot explain the entire first-read difference between the two schedules.

At 32K each layer projects queries in four groups of up to 8,176 rows. The selected version reuses the same CPU query weights, prepares one subsequent input and submits the join without waiting for it at the end of each group. The normalized queries still consume all four results before attention. The model keeps the same 2,044-token attention boundaries, rotary positions and quantized history.

We measured six complete layers per schedule in a separate process using the same screening input and excluded layer one from the medians. In the feed-forward experiments we prepared the next block during the current down projection. The measured wait after the down projection fell from about 29–31 milliseconds per layer to about 11–12 milliseconds in several variants. Some of that time shifted into later operations. The previous build's median layer time also moved from 6.945 seconds at the start to 7.033 seconds at the end. Host intervals can contain asynchronous work and cannot be added as independent savings.

## Measurement scope

All runs used one 24 GiB AWS M4 with Qwen3-14B, 4-bit weights, a 4-bit key/value cache, 4× YaRN and greedy decoding. The trial plan excludes loading and tokenizing the document, loading the model and displaying the answer. Peak memory is a sampled process estimate. Short spikes can be missed.

[Plan digest](plans.sha256) · [Implementation and measurement protocol](../../../scripts/first_read/README.md#cpu-and-gpu-synchronization) · [Previous verified results](../mm/README.md)
