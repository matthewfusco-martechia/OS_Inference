# OSLO Inkling 2 Mini on the Oscilla engine

The [AWS M4 comparison](../m4/README.md) repeats the standalone Inkling study on a dedicated 24 GiB Mac and checks Qwen3-14B long-context retrieval in a separate engine build.

The [90 tok/s experiment](throughput/README.md) tests lossless decoder-weight storage and parallel depth reductions against the previous tuned profile.

See the [follow-up kernel comparison](kernels/README.md) for repeated 32-prompt trials, new answer checks and the memory cost of larger Metal command buffers. The measurements below describe the initial integration at `eb3227e`.

Apple M5 Pro, 48 GiB, 21 December 2026. The original 8,900,222,485 bytes of weights are linked into the standalone configuration. Temperature zero, full cache precision, no draft model. [Build, architecture and benchmark procedure](../../Apps/InklingBench/README.md).

The hybrid runs the C++ session and Metal expert projections plus activation in Oscilla. It depends on vMLX for the rest of the graph. The baseline is the same Release executable using the vMLX Swift iterator, without the Oscilla kernel hook active. The two arms change both generation control and expert execution. The measurements cannot assign the benefit to either change alone.

## Repeated short comparison

[Four alternating pairs](repeat.json), counting and Python code, 517 generated tokens per arm per pair. All eight processes started at a sampled 0% GPU utilization. There were no system swap-outs during these measurements. That cannot rule out all background activity.

| Pair in order | vMLX tok/s | Oscilla hybrid tok/s |
|---|---:|---:|
| MLX first | 61.37 | 71.59 |
| Hybrid first | 58.65 | 66.64 |
| MLX first | 52.62 | 61.91 |
| Hybrid first | 54.65 | 65.91 |
| Median | 56.65 | 66.27 |

The hybrid improved median decode speed by 17.0%. Median total time across the two prompts fell from 9.536 to 8.192 seconds, a 14.1% reduction. Median of the per-run first token medians was 217 ms versus 210 ms. The [initial two pilot pairs](first-short.json) are separate because the first MLX arm started at 98% GPU utilization and recorded swap-outs. No trial establishes sustained 75 tok/s.

## Full suite

| Order | vMLX tok/s | Hybrid tok/s | vMLX total | Hybrid total | vMLX vs hybrid swap-outs |
|---|---:|---:|---:|---:|---:|
| [vMLX first](first-full.json) | 48.89 | 59.06 | 100.33 s | 83.35 s | 710 vs 0 MB |
| [Hybrid first](reverse-full.json) | 49.30 | 57.18 | 96.99 s | 85.27 s | 594 vs 46 MB |

All four runs matched each other and the archived 4,396 generated tokens exactly across 32 cases, excluding warm-up. A previously capped time calculation remained incomplete. This confirms deterministic agreement for this suite only. The test does not measure general intelligence or equivalence on new inputs. Each hybrid run dispatched 210,960 expert blocks including lookahead. The reference dispatched zero. Peak MLX allocation was about 9.59 GB throughout. No physical RAM saving was established.

The hybrid saved 16.98 and 11.72 seconds across the full suite. The machine swapped more during both MLX arms, so the full-suite gaps cannot be attributed entirely to native code. The reverse hybrid process also started with 81% sampled GPU activity. The four short repeat pairs provide the cleaner timing comparison. A larger independent suite and longer idle-machine runs would be needed before changing defaults.

The existing engine check reported five passes and no failures. Two 4B regression checks were skipped because the local reference was unavailable. The C++ scheduler checks and standalone shader compilation passed. The dedicated text launcher correctly returned 323 for 17 times 19.
