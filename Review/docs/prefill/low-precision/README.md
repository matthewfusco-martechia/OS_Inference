# What low-precision matrix multiplication changed

**Keep the existing M5 Pro routes and the existing M4 route at 8K.** Keep the new 32K M4 kernel available for further research. It won all four comparisons on two documents, saving roughly one second on a four-and-a-half-minute read. None of the end-to-end tests cut the original wait by 60%. All the experimental builds used for model inference reproduced the original predictions and active cache on their own machine. The experiments did not change the Oscilla application or any production defaults.

## First token on new documents

Each value is a mean in seconds over a dictionary and a maintenance log. The target is 40% of the original latency. The final column compares the candidate to the best previously verified research route, which is a stricter test than comparing it to the original.

| Device | Input | Original | Current | Candidate | Target | Current saving vs original | Candidate saving vs current |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 Pro | 8K | 9.036 | 8.030 | 8.277 | 3.615 | 11.14% | −3.07% |
| M5 Pro | 32K | 49.210 | 43.250 | 43.812 | 19.684 | 12.11% | −1.30% |
| M4 | 8K | 71.772 | 50.568 | 50.533 | 28.709 | 29.54% | +0.07% |
| M4 | 32K | 382.661 | 271.175 | 270.062 | 153.064 | 29.13% | +0.41% |

The M5 Pro candidate lost all four comparisons. On M4 the 8K change won one pair. At 32K the new M4 kernel saved 0.80 seconds on the dictionary and 1.43 on the maintenance log. The latter control recorded 18% GPU activity just before launch, despite two earlier low readings. A difference of this size needs another check.

### M4 confirmation in reverse order

We ran the same two documents again with an empty prompt cache, reversing the build order within each pair. All four pre-launch GPU readings were zero. The [confirmation](repeat.json) used the original registry and binaries.

| 32K document | First build | Current | Candidate | Saved |
| --- | --- | ---: | ---: | ---: |
| Maintenance log | Current | 271.343 s | 270.106 s | 1.237 s |
| Dictionary | Candidate | 270.513 s | 270.208 s | 0.305 s |
| Mean | | 270.928 s | 270.157 s | 0.771 s |

The second comparison saved 0.28%. Peak sampled memory reached 11.393 GiB for the candidate versus 11.095 GiB for the control in this pair of repeats. All predictions matched the previous original on the same inputs. Two distinct documents, each read twice, are too few to estimate the gain on other document types. Keep this route opt-in for broader testing. The first comparison and repeat have separate averages.

### Experimental controls

We used Qwen3-14B with affine 4-bit weights, 4× YaRN, a 4-bit KV cache and greedy decoding. Both machines used the same four synthetic prompts. The 8K and 32K cases contain 8,192 and 32,704 tokens respectively. Each process started with zero reusable tokens. After model initialization the timer ran from prepared token IDs to the first generated ID. File import, tokenization and display are outside the measurement. A first dispatch may include kernel compilation. Each document was timed once per build, with reverse order on the second document. Cache diagnostics run separately and never enter timing averages.

The 48 GiB M5 Pro uses `m5extended` for 8K and the [confirmed attention kernel](../metal-core/README.md) in `m5attnl` for 32K. The 24 GiB AWS M4 uses `daysyncsb` and `dayarchlb`. Each host has its own original and reference measurements. The new kernels change projections only. Attention, the native decoder and the tokenizer stay fixed relative to that host's current route. This study measures OS Inference builds with MLX-backed prompt processing. It does not time the macOS app or the Inkling checkpoint.

## What happened inside the GPU

**M5 Pro.** The first implementation writes decoded BF16 weights into threadgroup memory in the order required by the Metal matrix instructions. Each lane can then read a 16-byte fragment directly. The extra work in the writes can offset that benefit. A second implementation decodes into registers without a shared weight tile or intergroup barriers. That duplicates unpacking across SIMD groups.

We probed 78 shapes using the checkpoint weights of layers 0, 19 and 38 with seeded BF16 activations. Each shape has two warmups and eight timed dispatches, with paired order balanced. The results weight the per-shape medians by the number of matching chunks. Every output byte was compared to MLX. The probes exclude attention, the cache-only layer and most of the engine.

| M5 Pro matrix test | 8K shapes | 32K shapes | Accuracy |
| --- | ---: | ---: | --- |
| Lane-ordered tiles, median saving over four runs | +2.99% | −0.69% | 78/78 exact on every run |
| Direct register decoding, one run | −24.34% | −24.75% | 78/78 exact |
| Weights expanded ahead of time | Excluded | Excluded | 66/78 exact |

At 8K the isolated lane-ordered saving varied from −0.28% to +7.68%. Only the two large feed-forward gate and up projections won on every run. We tried just those two operations on **four new 8K documents**. The [selective build](selective/verified.json) changed 312 of 1,092 projection calls. It won two of four comparisons, averaging 8.542 seconds versus 8.474 for the current route and 9.266 for the original. The extra 0.068 seconds rules out adoption. All three scored 20/21 fields and three fully correct answers. All 256 timed predictions and the separate cache diagnostic matched.

The pre-expanded BF16 comparison stopped on its first mismatch. A separate [untimed diagnostic](kernels/dense-audit.json) reproduced the mismatch and counted 76,127 changed values across 1,068,450,816 outputs. All 12 down-projection cases differed. These use a reduction length of 17,408. Every other case matched. The diagnostic used one operation's expanded weights at a time. It supplies no latency or memory claim for a fully expanded model.

**AWS M4.** The new full-tile kernel interleaves adjacent BF16 weight rows, doubles the reduction step from 16 to 32 and preserves FP32 accumulation order. Threadgroup barriers halve while scratch space increases from 6 to 10 KiB per group. Incomplete row tiles use the previous loop. An isolated instrumented build [passed 11 checks](kernels/m4probe-verified.json) of full tiles, partial rows and fallback. The timing process used the uninstrumented header. All four projection shapes matched the original bit for bit. Median time fell 1.38–1.76% and the kernel won 15 of 16 timed pairs. The CPU, attention and scheduling still contribute to the first-token wait.

## Accuracy and memory

| Device and length | Current peak | Candidate peak | Timed predictions matched | Cache digest | Benchmark fields correct | Numeric fields in place |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| M5 Pro 8K | 9.522 GiB | 9.522 GiB | 128/128 | Match | 15/16 | 15/16 |
| M5 Pro 32K | 10.957 GiB | 10.958 GiB | 128/128 | Match | 4/16 | 10/16 |
| M4 8K | 8.902 GiB | 8.902 GiB | 128/128 | Match | 14/16 | 14/16 |
| M4 32K | 11.189 GiB | 11.095 GiB | 128/128 | Match | 5/16 | 12/16 |

The original, current and candidate gave the same answers within each row. We checked 64 forced greedy predictions per document, including positions after a stop, and independently decoded visible answers. Exact agreement includes mistakes. The two Macs can generate different responses to the same input. Neither answered either 32K document exactly. This is a check for regressions on these inputs. Broader reasoning, instruction following and real document accuracy remain untested here.

The frozen scorer extracts only six-digit numbers. A malformed first field in the 32K dictionary shifted the remaining numbers and produced 0/8 on both devices. An [additional count](fields.json) keeps each numeric run in its original position, yielding 6/8 and 7/8 on this document. It still counts malformed numbers as errors. The extra count does not change the benchmark or the acceptance rule.

Peak is the largest sampled process resident estimate including mapped model pages. It can miss short spikes. All primary runs recorded zero swap-outs. The primary M5 Pro traces contain 275 samples with no missed readings. The M4 traces contain 1,766 samples with one missed reading. None of the primary candidate timings exceeded 12 GiB. Separate diagnostic peaks and timings are excluded.

## Where to focus next

**M4 needs a different CPU/GPU split or faster CPU execution to reach the target at these rates.** We reran the original [CPU matrix benchmark](../../../scripts/first_read/mm_cpu.cpp) on the same M4, using the 12 shapes assigned to Accelerate, four layouts and four timed calls per layout. All 192 timed calls matched the FP32 and BF16 reference. We multiplied the median time for each active layout by its call count across 39 full layers.

| M4 workload | CPU calls | Estimated CPU time | Fastest layout per shape | Entire target time |
| --- | ---: | ---: | ---: | ---: |
| 8K | 195 | 36.64 s | 36.43 s | 28.71 s |
| 32K | 663 | 211.48 s | 209.81 s | 153.06 s |

These [estimates](cpu.json) assume serial CPU products and full overlap with all other work. They exclude layout conversion. The earlier CPU samples yielded 36.60 and 210.36 seconds. Neither run directly measured the CPU timeline inside the model. The next experiment should record completion times on both devices per layer, then test changing the CPU share of gate, up and down projections. Preserve the original summation order within each output.

On M5 Pro, the current paths need another 55.0% and 54.5% reduction to meet the original targets. If a future optimization affects 70% of current end-to-end time, that part would have to run about 4.7× faster at 8K and 4.5× faster at 32K. These are [conditional estimates](budget.json). The first 8K projection sample extrapolated across 39 layers already exceeds the full measured wait, so there is no defensible projection-only estimate for that run. Measure the GPU time spent in projections and attention inside the engine before investing in further tile layouts.

## Verification and reproduction

See the [experiment protocol](../../../scripts/first_read/M5.md#low-precision-matrix-experiments), [M5 Pro results](m5/verified.json), [M4 results](m4/verified.json) and [file digests](SHA256SUMS). The CPU replay needs Python 3.11 or newer, tokenizers 0.22.2, the matching Qwen3 tokenizer and the same dictionary. From the repository root run

```bash
python3 -I -B scripts/first_read/low_replay.py --tokenizer "$OSCILLA_MODEL_DIR/tokenizer.json"
```

Use `--dictionary FILE` for a copy of the source word list on a different system. The replay checks the archive, pinned builds, prompt generation, timing order, token sequences, answer scoring, cache digests, sampled memory and matrix comparisons. It needs no model weights or GPU. Reproducing the timings requires the private build workspaces and compatible hardware.
