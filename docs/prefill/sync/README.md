# CPU and GPU synchronization on the AWS M4

**Verified 24 December 2026 · Qwen3-14B · First read of a new document**

**Use the single-pass joins for the next 8K research baseline and keep the previous 32K schedule.** The 8K change reduced the mean wait by 0.76 seconds across four new documents. Preparing query inputs early at 32K added 0.20 seconds on average. The best measured wait at each length was about 29% shorter than the original. Both lengths stayed under 12 GiB of sampled process memory and missed the 35–40% latency target. Production defaults are unchanged.

## Fresh documents

Each row summarizes four fresh documents, with the original and previous builds rerun on the same inputs. The clock measures time to first token. Peak memory is the largest sampled process estimate among those reads. Generation speed is the median after the first token.

| Input | Build | First token | Time saved vs original | Peak | Generation |
| --- | --- | ---: | ---: | ---: | ---: |
| 8K | Original | 71.79 s | — | 9.35 GiB | 11.39 tok/s |
| 8K | Previous | 51.50 s | 28.27% | 8.90 GiB | 11.39 tok/s |
| 8K | **Single-pass joins** | **50.74 s** | **29.33%** | 8.90 GiB | 11.40 tok/s |
| 32K | Original | 382.68 s | — | 10.58 GiB | 8.86 tok/s |
| 32K | **Previous** | **272.64 s** | **28.75%** | 11.54 GiB | 8.87 tok/s |
| 32K | Query lookahead | 272.84 s | 28.70% | 11.51 GiB | 8.86 tok/s |

The 8K build improved on the previous one by **1.48%** and won four of four comparisons. Routing accounts for about 70% of the total gain. At 32K the new schedule won two of four and increased the average wait by **0.07%**. It saved 0.03 GiB at peak. With one timing per method per document, these small differences merit another comparison before deployment.

| Input | Document | Original | Previous | New | Seconds saved vs previous |
| --- | --- | ---: | ---: | ---: | ---: |
| 8K | Dictionary | 71.79 | 50.77 | 50.71 | 0.06 |
| 8K | Logbook | 71.80 | 51.03 | 50.79 | 0.24 |
| 8K | Program | 71.79 | 51.32 | 50.70 | 0.62 |
| 8K | Routing | 71.78 | 52.87 | 50.75 | 2.13 |
| 32K | Dictionary | 382.69 | 273.27 | 273.04 | 0.24 |
| 32K | Logbook | 382.63 | 272.60 | 273.44 | −0.85 |
| 32K | Program | 382.74 | 272.34 | 272.59 | −0.25 |
| 32K | Routing | 382.65 | 272.36 | 272.29 | 0.07 |

The fastest observed builds need to save another **4.07 seconds at 8K** and **23.90 seconds at 32K** to reach 35%. At 40% the gaps are 7.66 and 43.04 seconds. Calculations use unrounded measurements. We tested each length separately. A combined dispatcher would need its own test.

## Output and verification

All three methods agreed on **2,048 of 2,048** forced predictions across the eight new documents, including positions after the first stop. The eight visible answers also agreed. Separate cache audits matched another 128 predictions and active cache digests across all 40 layers, covering 377,487,360 bytes at 8K and 1,507,000,320 bytes at 32K.

All methods got **2 of 8** responses exactly right. At 8K the dictionary and logbook passed, with 17 of 21 requested values correct across the four tasks. At 32K the score was 15 of 21 values and zero fully compliant responses. The program answer correctly computed 112 but included an explanation against a number-only instruction. Other 32K responses substituted or repeated values. These findings support output fidelity on these inputs. They leave broader accuracy and reliability open.

Two checks independently reproduced the timing, scores, sampled memory peaks and target decisions. The archive covers 12 screens, six audit runs and 24 timed reads, with 6,830 process samples and no recorded failures. Only the timed reads enter the tables above. Both checks rejected 14 altered comparisons. The second also rejected two reused prompts and two replaced control builds. The [selection record](selection.json) matches the pre-confirmation plan digest.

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

## Scope and checks

We ran Qwen3-14B with 4-bit affine weights, a 4-bit KV cache, 4× YaRN and greedy decoding on one 24 GiB AWS M4. Every model invocation started a new process and an empty prompt cache. The measurement starts at the prepared token IDs after model initialization. It excludes loading the model, file I/O, tokenization and application rendering. The 32K input contains 32,704 tokens so a 64-token screen fits within 32,768. Fresh reads use the extended context profile for 256 predictions.

The prior builds and original controls have the same executable hashes, generated Metal sources and settings as the [matrix study](../mm/README.md). We recorded the [plan digest](plans.sha256) before testing fresh prompts and varied the order of methods by document. The independent checker excludes the 16 fresh documents from the two preceding studies. The synthetic tasks test retrieval, conditional routing, a short program and strict output formatting. They provide limited evidence about general capability. Sampled peak process estimates can miss brief spikes. The [memory method](../ff/README.md#what-the-measurements-can-establish) is unchanged.

[Build and replay instructions](../../../scripts/first_read/README.md#cpu-and-gpu-synchronization) · [Selected settings](plans.json) · [Recorded trials](trials.json) · [Memory counters](memory.json) · [Full report](verified.json) · [Independent replay](independent.json) · [Layer and kernel checks](diagnostics.json)
