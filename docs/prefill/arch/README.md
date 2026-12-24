# Fused projections and direct attention panels on the AWS M4

**24 December 2026 · Qwen3-14B · First read with an empty prompt cache**

**Keep the previous 8K path and advance the new 32K layout for further testing.** The 8K change saved 31 milliseconds on average. The 32K change saved 2.19 seconds, or 0.80%, and won all four comparisons against the previous build. The total improvement over the original engine is about 29% at each length. Neither met the 60% target.

## Fresh-document results

Each row summarizes four fresh inputs. The original and the [previous research builds](../sync/README.md) ran again on the same M4 and the same documents. Time to first token starts after model initialization at the prepared token IDs. File loading, tokenization and UI time are outside the measurement.

| Input | Original | Previous | New | Reduction vs original | New sampled peak | Goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 tokens | 71.80 s | 50.97 s | 50.94 s | 29.06% | 8.90 GiB | 28.72 s |
| 32,704 tokens | 382.75 s | 272.86 s | 270.68 s | 29.28% | 11.37 GiB | 153.10 s |

| Document | 8K previous | 8K fused | 32K previous | 32K direct |
| --- | ---: | ---: | ---: | ---: |
| Dictionary | 50.84 | 49.68 | 272.91 | 270.93 |
| Logbook | 50.66 | 49.97 | 272.78 | 270.49 |
| Program | 50.96 | 50.94 | 272.24 | 271.95 |
| Routing | 51.40 | 53.16 | 273.53 | 269.34 |

Times are seconds. The slower 8K routing run offset almost all the other gains. The 32K savings ranged from 0.29 to 4.20 seconds. With one observation per method per document, the magnitude of the gain remains uncertain. The previous builds peaked at 8.90 and 11.36 GiB. The 32K memory improvement seen in screening disappeared on fresh reads. The [process estimate](../ff/README.md#what-the-measurements-can-establish) can miss brief spikes.

## What changed

- **8K.** The GPU shared an input tile between gate and up projections, accumulated each product in FP32 and rounded to BF16 before computing the activation. Writing the activation directly avoided storing both full intermediate GPU results. The 64-column and 32-column versions took 56.40 and 55.52 seconds on the screen. Both passed direct bit comparisons. We carried the 32-column version into the fresh comparison.
- **32K.** We gathered attention outputs directly into the next projection’s input panels. Single-pass joins combined CPU and GPU outputs and, where applicable, added the residual after BF16 rounding. All ten direct layout checks passed. The screen took 275.43 seconds versus 274.29 previously. We retained the variant for a fresh comparison to measure the memory tradeoff. In separate six-layer profiles the median layer time excluding the first layer fell from 7.03 to 6.91 seconds. Host intervals include overlapping work.
- **Choice by input length.** The research rule requires agreement, a sampled peak below 12 GiB and a win on every document before preferring a new build. This gives separate recommendations for the two measured lengths. There is no production dispatcher or claim about other prompt lengths, models or devices.

## Quality and verification

The two new builds matched all **2,048 forced predictions** and all eight visible answers from the original engine, including errors. Both active cache digests across 40 layers matched on separate audits, as did 128 additional predictions. Every method achieved **2/8 strict answers**, both logbooks, with 17 of 21 requested values correct at each length. These tests check fidelity on specific tasks. They leave broad accuracy and intelligence unresolved.

The model used 4-bit affine weights, a 4-bit KV cache, 4× YaRN and greedy decoding. We varied execution order by document. The 37 records comprise seven screens, six separate cache checks and 24 timed reads. Only the last group determines the performance comparison. The [frozen plan](plans.sha256) fixes executable identities and settings. The independent replay excluded 24 earlier test prompts and checked the 5,726 process samples. All work ran in one exclusive M4 queue.

## What reaching 60% would require

For 39 full layers and a final key/value projection, the [work estimate](decision.json) counts two operations per multiply-add for the dense matrices and causal attention. It excludes the final token, vocabulary head, normalization, softmax, rotary positions, copies and conversion. This gives about 238 and 1,270 trillion useful operations respectively. The recommended builds sustain roughly 4.7 trillion useful operations per second. To meet the goal on the same workload would require about **8.3 trillion per second**, a 1.77× increase.

Earlier standalone CPU and GPU gate measurements sum to about 5.6 trillion operations per second. The shapes and concurrency differ from full inference, so this comparison cannot establish a hardware ceiling. The next useful experiment is a throughput comparison of alternative matrix backends on these exact shapes, including conversion, simultaneous CPU/GPU execution and bitwise output checks. Compare end-to-end performance against other engines on the same checkpoint and hardware before making competitive claims.

## Replay

From the research repository root, use Python 3.11 or later. The archived checks need no GPU or model.

```sh
set -eu
tools=scripts/first_read
root=docs/prefill
study=$root/arch
pin=$(cat "$study/plans.sha256")
python3 -I -B -S "$tools/arch_run.py" verify "$study" --require-complete --plans-sha256 "$pin"
python3 -I -B -S "$tools/arch_check.py" "$study" --sync "$root/sync" --mm "$root/mm" --ff "$root/ff" --plans-sha256 "$pin"
python3 -I -B -S "$tools/arch_evidence.py" "$study"
python3 -I -B -S "$tools/arch_decision.py" "$study" "$root/mm" "$pin"
```

For new builds, follow the [isolated M4 setup](../../../scripts/first_read/README.md#cpu-and-gpu-synchronization). Use the current first-read scripts in an `arch` directory alongside the existing experiments. Apply `arch_short.py` to two fresh copies of `sourcedaysyncsb` named `sourcedayarchs` and `sourcedayarchsb`. Use `--narrow` for the latter. Supply the prior 8K gate and down flags at build time. Apply `arch_long.py` to a fresh copy of `sourcedaymmttb` named `sourcedayarchlb`. Use the same build scripts, the registered environments in [plans.json](plans.json) and the study-specific `arch_run.py` runner. Profile the previous and direct 32K builds with `ff_probe.py --arch 6` using tags `prior` and `direct`. Select both candidates before fresh prompts and save the new canonical plan digest.

[Trials](trials.json) · [Counters](memory.json) · [Diagnostics](diagnostics.json) · [Full verification](verified.json) · [Independent replay](independent.json) · [Decision](decision.json)
