# First reads on the AWS M4

23 December 2026 · OS Inference · Qwen3-14B 4-bit · 24 GiB Apple M4 · Ireland

**The new engine configuration was faster and used less peak memory than the previous optimized build on all eight new documents.** It missed the goal of cutting the original wait by more than 30% at both lengths. Both optimized builds used more memory than the original.

[Every comparison and screen](report.md) · [Independent verification](verified.json) · [Run records](trials.json) · [Controls](controls.json) · [Experiment code](../../../scripts/first_read/README.md)

## How long did the first token take?

| Prepared input | Original | Previous optimized | New candidate | Saved vs original | Extra time to save for 30% |
|---|---:|---:|---:|---:|---:|
| 8,192 tokens | 71.76 s | 51.85 s | **50.82 s** | **29.18%** | 0.59 s |
| 32,704 tokens | 382.06 s | 299.48 s | **292.57 s** | **23.42%** | 25.13 s |

The new configuration saved another 1.02 seconds at 8K and 6.91 seconds at 32K compared with running the previous optimized engine on the same documents. No individual run crossed 30%. Median generation speed was effectively unchanged at about 11.42 and 8.88 tokens per second.

## How much memory did it use?

| Prepared input | Original | Previous optimized | New candidate | Saved vs previous | Extra vs original |
|---|---:|---:|---:|---:|---:|
| 8,192 tokens | 9.35 GiB | 12.21 GiB | **11.10 GiB** | 1.11 GiB (9.1%) | 1.74 GiB |
| 32,704 tokens | 10.58 GiB | 13.99 GiB | **13.00 GiB** | 0.99 GiB (7.0%) | 2.43 GiB |

Each number is the highest sampled process memory estimate across four inputs, including mapped weights. Unsampled spikes are possible. No trial used to calculate these results reported a swap-out. Savings are calculated before rounding.

## Follow-up with reduced temporary storage

The follow-up changed the last feed-forward projection. Accelerate computed a rectangle of 4,608 rows by 2,560 output columns. The GPU computed the rest. That allowed the activation kernel to widen only the rows needed by the CPU.

The follow-up averaged **50.52 s** with a **10.99 GiB** peak. This cut the original wait by **29.60%**, leaving **0.29 s** to save. It used 1.22 GiB less than the previous optimized build and 1.64 GiB more than the original. It matched all 1,024 predictions, both exact answers and the active cache digest. It reused the same four inputs and controls after the primary comparison. The 0.30-second improvement over the primary candidate is small enough to warrant another test on new inputs.

At 32K this variant passed the separate cache check. On the single screening document it took 292.63 s with a 12.72 GiB peak, compared with 292.96 s and 12.87 GiB for the primary candidate on that document. The 32K follow-up has no four-document validation.

## Did the answers change?

All three engines produced the same visible answers, with identical predictions at all 2,048 measured positions. The separate diagnostic checks also matched all 128 predictions and the digests of 377,487,360 active cache bytes at 8K and 1,507,000,320 bytes at 32K.

**The original model struggled with these tasks.** Two of eight answers fully met the instructions. All three engines got the same results.

| Task | 8K | 32K |
|---|---|---|
| Dictionary lookup | 8 of 8 codes in order | 7 of 8 codes in order |
| Logbook lookup | 8 of 8 codes in order | 6 of 8 codes in order |
| Evaluate a Python expression | Returned 112, expected 44 | Correct result of 58 with an explanation. The prompt required only the number. |
| Select approved routes | 2 of 4 codes in order | 2 of 4 codes in order |

The reference and candidate had the same failures. This small synthetic comparison cannot demonstrate general intelligence equivalence, reliability on natural documents or safety for a production rollout.

## What changed?

The candidate uses the grouped prompt reader with a 1,536 MiB temporary MLX allocator cache limit. It reuses CPU buffers, combines activation and packing work, and changes how the GPU schedules matrix multiplication and attention. The attention kernel keeps a 16-key reduction order with BF16 query and key inputs, FP32 scores and accumulation, and separate key and value storage. Each device computes whole dot products. Weights, native decoding, 4-bit K/V precision, 4× YaRN and the original attention boundaries were preserved.

The same candidate was used for both lengths. In the two-document 8K screening set it averaged 50.52 seconds against 50.49 for the fastest alternative, with a lower sampled peak of 11.18 versus 11.49 GiB. Its 32K screen and separate cache check also passed. The previous optimized engine was the overnight winner at each length, rerun here on the new documents.

An early 32K schedule created a four-row attention call and matched only 48 of 64 predictions. We rejected it. A [standalone check](edge.txt) reproduced differences for four and eight rows. We also rejected full-layer scheduling on performance and memory grounds. Isolated kernel results are available for [matrix multiplication](tiles.txt), [attention placement](dayatt2.txt), [BF16 inputs](dayatt3.txt) and [query block sizes](dayatt4.txt).

## Measurement and reproducibility

Four new synthetic documents at each length were each run on all three builds. Each run started with an initialized model in a fresh process, prepared input IDs and zero reused prompt tokens. Time to first token excludes startup, file ingestion, tokenization and network latency. The sequence of engines varied by document. The first original controls were recorded earlier on this same host. The model generated 256 greedy predictions per request including any positions after a stop marker. Only the visible answer was scored. Diagnostics ran separately.

The primary build was `dayf:attnlean:1536` from research commit `c0d3736`. The follow-up was `dayj:attnrectc:1536` from `23e9264`. The comparison harness is recorded at `7960d26`. The MLX revision was `f7184693987515412daf57f0fc2f4e2066a57524`. The benchmark is isolated from the macOS app and OSLO Inkling. No production default changed.

[The verification script](../../../scripts/first_read/verify_final.py) checks the eight document triples, binaries, shaders, prompts, prediction IDs, visible scores, active cache digests, sample counts and swap activity. The archive includes the control records for independent review. To recompute without loading a model, copy `controls.json` and `trials.json` into a scratch directory on a research host and run the following from the repository root.

```bash
python3 -I -B -S scripts/first_read/summarize.py "$scratch"
python3 -I -B -S scripts/first_read/verify_final.py "$scratch"
```

**Recommendation.** Keep this configuration available for opt-in Qwen3-14B experiments. Test longer natural documents and additional devices before considering a default change. A rollout would need to account for the added memory relative to the original engine and the remaining long-context accuracy errors.
