# Overlapping CPU and GPU work saved 16 seconds at 32K

23 December 2026 · AWS M4, 24 GiB · Qwen3-14B at 4 bits · 4-bit attention cache · 4× YaRN

**The new 32K schedule cut the wait by 15.96 seconds on average compared with the previous optimized build.** All four documents were faster. Peak process memory rose by 1.76 GiB. At 8K the previous build had the lower average wait and peak. Neither candidate reached the 30% goal on the held-out inputs.

[Every input and screening run](report.md) · [Independent check](independent.txt) · [Measurements](trials.json) · [Frozen plans](plans.json) · [Controls](controls.json) · [Replay instructions](../../../scripts/first_read/README.md#long-context-attention-follow-up)

## Time to the first token

| Prepared tokens | Original | Previous optimized | Candidate | Candidate vs original | Time still needed to reach 30% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 71.77 s | **50.62 s** | 51.04 s | 28.88% less | 0.80 s |
| 32,704 | 382.07 s | 292.84 s | **276.87 s** | 27.53% less | 9.43 s |

The first token arrived sooner at 32K because the CPU and GPU did more work at the same time. Preparing the CPU’s views of the attention output before launching the final GPU workload shortened one measured stage from 1.56 to 0.67 seconds per layer. Some waiting moved into the next stage. We adjusted the sizes of the attention panels, narrowed the gate result sooner and reduced the amount of memory retained for reuse. The [layer profiles](profiles.json) separate these effects from the full-request measurements.

The 8K candidate combined CPU and GPU output assembly. It reached 30.06% on one screening document. On new inputs it beat the previous version three times by 0.18 to 0.34 seconds, but took 2.42 seconds longer on the program example. All four timings count. **Keep the previous 8K schedule.** The small sample does not explain the slower run.

## Memory and generation

| Prepared tokens | Original peak | Previous peak | Candidate peak | Median decode, original → candidate |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 9.35 GiB | 11.20 GiB | 11.25 GiB | 11.41 → 11.41 tok/s |
| 32,704 | 10.58 GiB | 13.29 GiB | 15.05 GiB | 8.89 → 8.87 tok/s |

These are the largest sampled process estimates across four inputs, including mapped weights. They can miss brief spikes. No selected run recorded swap-outs. The 32K screen with the lowest measured latency took 276.19 seconds at 15.28 GiB. We selected a 277.19-second candidate that used 13.93 GiB in screening. Its peak reached 15.05 GiB on the new inputs. The allocator’s cache setting is independent of total process memory. The 32K path remains experimental.

## What matched

All three versions produced identical visible answers and the same 2,048 forced greedy predictions, including positions after the first stop marker. Separate diagnostic runs matched all 128 predictions and the original digests of 377,487,360 and 1,507,000,320 active cache bytes. They contribute no timing data.

Only the dictionary lookup at each length passed exact scoring. All builds missed the logbook, code and routing tasks. These comparisons measure output preservation on the chosen inputs. They do not establish broad model quality or app latency.

## Reproducing the comparison

Each length had four fresh synthetic inputs, with method order varied by document. A run started in a new process with the model initialized and the input IDs prepared. It reused zero prompt tokens. Timings exclude startup, loading a document, tokenization and network latency. The original control and previous optimized build used the same inputs as the candidate. The [earlier campaign](../day1/README.md) used different inputs.

The candidate for each length was fixed before timing it on the new prompts. The first dictionary reference and previous-build measurements were taken earlier on this host. The [second verifier](../../../scripts/first_read/independent_attention_check.py) checks the frozen plan and regenerated prompt fingerprints, scores from the seeds, prediction IDs, method order, output agreement, timing arithmetic and table cells. It reads the archive directly without importing the primary verifier. It checks the recorded peaks but cannot reconstruct them from process counters in the public archive.

The study retains one failed 8K screen from an early merged-attention build. The process exited before producing a valid timing. A later build restricted that path to layers with a consumer for the split output. It completed successfully. The failed measurement remains excluded from the comparison.

The experiments were isolated from the app and engine defaults. The public build revisions for the 8K and 32K candidates are `586ea73` and `8da7795` respectively. See the [revision index](https://github.com/matthewfusco-martechia/OS_Inference/blob/main/docs/revisions.md) for older build identifiers.
