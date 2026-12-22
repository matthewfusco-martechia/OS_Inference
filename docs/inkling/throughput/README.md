# OSLO Inkling 2 Mini at a target of 90 tokens per second

**The target remains open.** Compact delivered 69.20 and 72.03 tok/s on the full suite under variable machine load. None of the 64 compact requests averaged 90 tok/s during decode. Keep `compact` opt-in. The test establishes output agreement and leaves the sustained speed benefit unresolved.

22 December 2026 on an Apple M5 Pro with 48 GiB of unified memory. The native Oscilla session and Metal kernels run inside a vMLX text graph. The original two weight shards occupy 8,900,222,485 bytes. Every trial uses one greedy response at a time, all 48 layer visits, eight selected experts per visit, the original cache precision and no drafter.

## What changed

The optional `compact` profile adds two changes to [the previous tuned profile](../kernels/README.md).

1. The decoder stores router and message-gate weights as BF16 only when every value converts back to the original FP32 bit pattern. Any mismatch keeps that array in FP32. The check runs when the decoder prepares its weights. The files on disk are untouched.
2. The [Metal reduction](../../../Sources/OscillaEngine/Inkling/DepthReduce.metal.inc) assigns one depth source to each lane of the first SIMD group. This parallelizes 47 attention and 48 post-attention reductions per step while retaining the sum order for each source and the softmax denominator. The original kernel handles unsupported source counts.

The [operation audit](audit.json) verified all 48 packed arrays, 285 depth outputs, 144 expert results, 144 sets of router choices and weights, and 312 attention projections in one four-token request. The benchmark disables expensive per-operation comparisons and retains checks on the entire output sequence and native block count.

## Timings under variable load

The [first full comparison](full.json) used a frozen copy of `21eaf98` for tuned and the new Release executable for compact. Each pass had 32 prompts, 4,396 generated tokens and 210,960 native expert blocks, excluding warm-up.

| Run in order | Decode tok/s | Total response time | Peak MLX | Swap-outs |
|---|---:|---:|---:|---:|
| Compact | 69.20 | 70.81 s | 9.58 GB | 0 |
| Frozen tuned | 66.13 | 73.76 s | 9.59 GB | 0 |
| Frozen tuned | 51.45 | 93.00 s | 9.59 GB | 2.82 GB |
| Compact | 72.03 | 67.61 s | 9.58 GB | 0 |

Compact pooled 70.59 tok/s. Frozen tuned pooled 57.88 tok/s. The third run started at 32% sampled GPU utilization and recorded substantial system swap-outs. This invalidates the aggregate gap as an estimate of the kernel benefit. Even the first pair offers only one observation per executable. The [preceding short comparison](repeat.json) pooled 78.53 tok/s for compact and 73.94 for frozen tuned, with no recorded swap-outs.

## Correctness and memory

Both full passes for each profile matched the same 4,396 tokens. One time question hit its 384-token limit before showing an answer. In a [separate extended check](extended.json) compact reproduced the saved MLX prefix and all 787 tokens through stop, answering **01:22**. The local launcher returned 323 for 17 × 19. The strict engine regression suite passed all seven checks.

The [ten additional answer checks](holdout.json) used a fresh MLX reference on the same questions as the previous study. Both paths scored 10/10 and shared all 1,153 generated tokens. These cases include a 1,529-token lookup prompt. Peak MLX allocation reached 10.57 GB for compact and 10.60 GB for MLX. MLX ran at 60.91 tok/s after starting at 91% GPU utilization. Compact ran at 41.52 tok/s with 419 MB of system swap-outs. This was a single fixed-order output check under uneven load.

Greedy agreement provides evidence on the tested inputs only. The suite does not evaluate general intelligence, stochastic sampling, images, interactive tools or the Oscilla macOS UI.

## Screening and limits

The [short trials](screen.json) used one counting request and one Python request for 517 generated tokens. Candidate changes included combining three projection launches, splitting gate normalization from projection, rearranging the gate mix and using smaller expert threadgroups. In the final kernel screen, compact storage plus the parallel reduction scored 80.08 tok/s. The selection excluded trials with competing workers, any recorded swap-outs or peak MLX above 9.8 GB. It preferred the regular buffer setting within 0.5% of the best rate. One earlier mixed-gate trial recorded 682 MB of system swap-outs. The screening figures are for choosing experiments.

Compact saves an estimated 84.93 MB of logical weight reads per generated token. Each of 48 router visits reads 128 × 2,304 values. The second and third passes through the 12-layer core use four message gates per layer, each with two 64 × 2,304 matrices. Saving two bytes per value gives 84,934,656 bytes. The estimate counts a weight once per use and excludes caches, activation traffic and KV state. The [synthetic bandwidth probe](bandwidth.json) measured median GPU reads of 260.68 and 257.45 GB/s before and after the first set of timed comparisons. It cannot establish how much physical bandwidth decoding used.

The final scheduling sweep used the same compact kernels. Its fastest short run used a 512 MiB and 512-operation buffer threshold with evaluation stride four. It reached 81.89 tok/s and peaked at 9.91 GB. The unmodified compact schedule ran at 45.76 and 79.23 tok/s at the two ends of the sweep, so the apparent advantage needs an isolated retest.

## Excluded runs

The [Metal trace and interrupted comparison](contention.json) started at 100% and 91% sampled GPU use, respectively. The trace saw 12.17 GB of system swap-outs. Its intervals overlap heavily and cannot establish useful GPU occupancy or an idle-time bottleneck. The same-binary tuned run generated the correct 4,396 tokens at 20.27 tok/s with 4.23 GB of system swap-outs. We stopped during the next arm to free the shared machine. These runs are excluded from the comparison.

## Reproduction

Follow the [build and benchmark commands](../../../Apps/InklingBench/README.md). Each process loads the checkpoint and runs a warm-up before measurement. Decode throughput pools generated tokens after each first token over time after each first token. Total response times include prompt processing through final synchronization. They exclude tokenization, model loading, warm-up, queue delays and UI. First visible time means the first ordinary token after the answer marker. Timings include reasoning tokens. Memory is peak MLX allocation in decimal GB. Swap-outs are system-wide.

The engine and OS Inference trials share a persistent lock. Sampling can miss unrelated GPU work. The previous day's 81.56 tok/s result used a different background load. Compare profiles within a session.
