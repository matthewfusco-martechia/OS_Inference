# The combined changes saved one second in a 32K screening run

23 December 2026 · Qwen3-14B, 4-bit weights and cache · AWS M4 with 24 GiB · 4× YaRN

**Keep the current defaults.** Combining earlier release of working arrays with weight reuse reduced time to first token by 1.01 seconds (0.36%) and the sampled process peak by 0.36 GiB on one logbook prompt. These small changes need repeated measurements. The earlier [eight-document comparison](../attention2/README.md) remains the best evidence across new inputs.

## One document with 32,704 prepared tokens

| Build | First token | Sampled peak | Late memory estimate | Decode |
| --- | ---: | ---: | ---: | ---: |
| Current 32K experiment, `dayp` | 276.33 s | 14.86 GiB | 11.99 GiB | 8.74 tok/s |
| Combined, `daymix` with shared weights | 275.32 s | 14.50 GiB | 11.14 GiB | 8.76 tok/s |

Both ran on the same host in separate, initialized processes with no shared prefix. The control ran first. An [earlier screen](../attention2/trials.json) with the same control executable and prompt measured 277.19 seconds and 13.93 GiB. That is a 0.86-second and 0.93-GiB spread between identical control configurations. The combined build’s peak falls between those two readings. Late memory is the median of the last four eligible samples, using the monitor’s elapsed time threshold of first-token latency plus three seconds.

The archived original took 382.06 seconds on the same prompt. The combined build reduced that wait by 27.94%, short of 30%. The timer excluded startup, tokenization, file loading and networking. The logbook is a reused screening input, so this result stays separate from the held-out results. No 8K or Inkling trials used the new code.

Both measured builds matched the original on all 64 forced predictions and recovered seven of eight logbook entries in the correct positions. Neither answered the whole question correctly. A separate run of the combined build matched the 64 routing predictions and the digest over 1,507,000,320 bytes of active key/value cache. The original and the candidate both missed that question too. The routing run contributes no timings.

## Why we chose this build

[The seven layer probes](layers.md) ran one at a time. The same optimized control ran first and last. Each process computed six layers and stopped. The timing median excluded the first layer. We kept the 768 MiB allocator cache setting, precision, model, prompt and attention boundaries fixed.

- **Memory alone** released temporary Swift arrays after their final consumers. Maximum active MLX memory at the measured boundaries fell from 12.534 to 11.286 GiB, with essentially unchanged median layer time.
- **Speed alone** reused query weights, combined the BF16 cast with output assembly and prepared the next block earlier. The median layer took 0.64% longer. Sharing the feed-forward weights as well took 0.67% longer.
- **Both changes plus shared weights** gave the lowest median layer time, 6,965.51 ms against a mean control median of 7,022.56 ms. Active plus cached MLX memory fell by 1.00 GiB at the sampled stage boundaries. That is why we chose this combination for the full screen.

The [stage timings](profiles.json) show where the remaining work sits. Preparing the final blocks fell from about 112 to 65 ms. The gate and up projections in those blocks still occupied 1,736 ms per layer. They are the largest measured interval and the next place to investigate. The intervals include CPU work and waits for asynchronous GPU work, so they cannot establish individual kernel durations.

## What the checks cover

The [build manifest](builds.json) includes 126 numerical check records across three experimental builds. All reported zero differences. The verifier regenerates the source changes and compares all ten files per build to their measured digests. The full runs required 780 split projections, 156 attention overlaps, the original token IDs and exactly matching visible answers. No measured run reused a prompt token or recorded swap-outs.

The [memory archive](memory.json) contains relative sample times and byte counters keyed by trial. It reproduces the peaks and late estimates for 40 completed runs from 6,280 process samples. The tests rejected 19 deliberately corrupted copies of the comparison and profile data. For each process sample, the estimate starts with dirty pages minus compressed or swapped pages, then adds clean and reclaimable pages. It includes wired mapped pages missing from that total and is bounded below by the total wired bytes. These samples can miss short peaks. The MLX counters in the layer probes measure different allocations and omit parts of the process.

[Full runs](screens.json) · [Recalculated comparison](check.json) · [Replay instructions](../../../scripts/first_read/README.md#shared-weights-and-array-lifetimes) · [Earlier comparison on eight new documents](../attention2/README.md)
