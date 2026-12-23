# How to read the benchmarks

Start with the question you want to answer. **How long before a new document produces a token?** Use the Qwen first-read study. **How fast does an answer stream once generation begins?** Use the Inkling decode study. The checkpoints, hardware and measurement intervals differ.

## Qwen3-14B on a 24 GiB M4

### Long-context attention

The [second comparison](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/qwen-prefill-m4/docs/prefill/attention2) used four new documents at each length. The candidate, previous optimized build and original engine all ran on each document. The candidates matched the original on 2,048 forced predictions and both active-cache audits. The three builds gave the same answers and each passed two of eight tasks.

| Input | Original | Previous optimized | New candidate | Candidate reduction vs original | Peak GiB, in the same order |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 71.77 s | 50.62 s | 51.04 s | 28.88% | 9.35 / 11.20 / 11.25 |
| 32,704 | 382.07 s | 292.84 s | 276.87 s | 27.53% | 10.58 / 13.29 / 15.05 |

At 32K, rearranging when the CPU prepares the attention inputs saved another 15.96 seconds compared with the previous optimized build. It also cost 1.76 GiB in peak process memory. At 8K, the new candidate won three of the four paired trials but lost on mean latency and peak memory. None of the eight held-out inputs achieved a 30% reduction.

To check the new results, switch to `codex/qwen-prefill-m4` and run `python3 -I -B -S scripts/first_read/independent_attention_check.py docs/prefill/attention2`. The [replay guide](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/qwen-prefill-m4/scripts/first_read) also shows how to regenerate the comparison from the trial records.

### Testing shared weights at 32K

In a [follow-up on one screening document](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/qwen-prefill-m4/docs/prefill/attention3), reusing weights and releasing temporary arrays earlier cut first-token latency from 276.33 to 275.32 seconds. The sampled process peak fell from 14.86 to 14.50 GiB. Repeating the control itself produced a 0.93 GiB spread across runs, so the evidence for a memory improvement is inconclusive. The new build matched all 64 logbook predictions and the separate 64-prediction cache audit. It missed both questions, as did the original.

The [replay instructions](https://github.com/matthewfusco-martechia/OS_Inference/blob/codex/qwen-prefill-m4/scripts/first_read/README.md) include a check of the sampled process peaks for all 40 completed runs in the two attention studies. The earlier eight held-out inputs remain the basis for comparing methods.

### Earlier first-read study

The [first-read study](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/qwen-prefill-m4/docs/prefill/day1) compares fresh requests using an initialized model and prepared input IDs. Each request starts in a separate process with no reused prompt tokens. The weights and key/value cache both use 4-bit storage. The model uses 4× YaRN. Wall time starts after model loading and tokenization.

| Input | Configuration | Mean first token | Reduction | Highest sampled peak |
| --- | --- | ---: | ---: | ---: |
| 8,192 | Original | 71.76 s | — | 9.35 GiB |
| 8,192 | Primary | 50.82 s | 29.18% | 11.10 GiB |
| 8,192 | Follow-up | 50.52 s | 29.60% | 10.99 GiB |
| 32,704 | Original | 382.06 s | — | 10.58 GiB |
| 32,704 | Primary | 292.57 s | 23.42% | 13.00 GiB |

Each row covers four inputs. The primary configuration ran at both lengths. The 8K follow-up changed the division of work on the last feed-forward projection and reused the four inputs. The 32K follow-up had one screening run and stays outside the table. The percentage uses unrounded paired means.

The primary path matched all **2,048 forced predictions**. A separate diagnostic compared the active cache bytes through a digest at both lengths. Matching predictions measure fidelity to this reference on these inputs. The original engine and the candidate both returned exact answers to only two of the eight tasks. Tests included dictionary lookup, logbook retrieval, a Python expression and route selection.

To verify the published tables without a checkpoint, use Python 3 on the Qwen branch. The commands write only to a new temporary directory.

```sh
git switch codex/qwen-prefill-m4
scratch=$(mktemp -d)
for file in controls.json trials.json; do
  cp "docs/prefill/day1/$file" "$scratch/"
done
python3 -I -B -S scripts/first_read/verify_final.py "$scratch"
cmp "$scratch/verified.json" docs/prefill/day1/verified.json
```

[Per-input timings](https://github.com/matthewfusco-martechia/OS_Inference/blob/codex/qwen-prefill-m4/docs/prefill/day1/report.md) · [Measurement code](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/qwen-prefill-m4/scripts/first_read) · [Earlier grouped projections](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/qwen-prefill-m4/docs/prefill)

## OSLO Inkling 2 Mini

The [Inkling harness](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/inkling-native/Apps/InklingBench) combines a C++ generation session and selected Metal operations with a vMLX graph. Each arm uses the same **8,900,222,485 bytes of text weights**. The tests use greedy decoding, one request at a time, full cache precision and no draft model.

| Study | Profile | vMLX decode | Oscilla decode | Total time per pass |
| --- | --- | ---: | ---: | ---: |
| [M4, 24 GiB](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/inkling-native/docs/m4) | Compact | 34.12 tok/s | 38.59 tok/s | 139.83 → 125.12 s |
| [M5 Pro, 48 GiB](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/inkling-native/docs/inkling/kernels) | Tuned | 72.75 tok/s | 81.56 tok/s | 66.55 → 59.98 s |

Decode throughput pools two passes of 32 requests. Total time includes prompt processing. On the M4, median time to the first token changed from 534 to 531 ms, while median completion time fell from 3.34 to 2.94 s. One calculation reached the output limit before producing visible text. The same-device M4 comparison matched all 4,196 scored predictions per pass.

Hardware and load matter. In a [separate M5 Pro run under variable load](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/inkling-native/docs/inkling/throughput), Compact produced 69.20 and 72.03 tokens/s. Compare profiles within a single study. A token sequence can differ across devices even when the visible answer agrees.

## Reproducing an experiment

Use the [revision index](revisions.md) to locate the public commit corresponding to a study’s original build ID. Pin the model, tokenizer, dependency versions, device and cache precision. Preserve the order of requests and keep cold, warm and repeated-prefix results separate. Report every timeout, swap-out, mismatch and skipped check.

The [Mac benchmark guide](mac-benchmarks.md) explains process footprint, mapped-weight residency and the limits of sampling. Peak MLX allocation in the Inkling reports covers a different set of memory than the process estimate in the Qwen reports.
