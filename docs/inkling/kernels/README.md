# OSLO Inkling on Apple M5 Pro

21 December 2026 · 48 GiB unified memory · local Release builds · 8,900,222,485 bytes of text weights · greedy decoding · full cache precision · no drafter

**Use `--profile tuned` for the next app integration test.** It delivered **81.56 tok/s** across two 32-prompt passes. Each of the 64 requests averaged at least 80.20 tok/s during decode. Pooled throughput improved 12.1% over vMLX and 2.3% over the previous Oscilla hybrid. Both hybrid builds exceeded 75 tok/s under these conditions. The measured improvement from the new work is the smaller of the two differences.

## Full comparison

| Engine | First pass tok/s | Reverse pass tok/s | Pooled tok/s | Mean time for 32 responses | Peak MLX |
|---|---:|---:|---:|---:|---:|
| vMLX Swift | 72.72 | 72.78 | 72.75 | 66.55 s | 9.59 GB |
| Previous hybrid | 79.66 | 79.79 | 79.73 | 61.27 s | 9.59 GB |
| **Tuned hybrid** | **81.45** | **81.68** | **81.56** | **59.98 s** | **9.59 GB** |
| Tuned with larger buffers | 82.07 | 82.08 | 82.07 | 59.43 s | 11.09 GB |

Tuned saved 6.57 seconds per suite versus vMLX, including prompt evaluation, and 1.29 seconds versus the previous hybrid. Larger buffers saved an additional 0.55 seconds at a cost of 1.49 GB more peak allocation on this suite. The memory difference grew to 6.13 GB on the longer lookup described below.

| Engine | Median first token | Median first visible answer | Median completion |
|---|---:|---:|---:|
| vMLX Swift | 201 ms | 1,457 ms | 1,627 ms |
| Previous hybrid | 200 ms | 1,361 ms | 1,506 ms |
| Tuned hybrid | 198 ms | 1,331 ms | 1,480 ms |
| Tuned with larger buffers | 192 ms | 1,312 ms | 1,465 ms |

The [eight full runs](long.json) used the same 4,396 generated tokens per pass. All matched the archived token IDs exactly. One time question reached its 384-token cap before a visible answer in all eight runs. It stays in the decode and completion measurements, leaving 62 visible answers per profile across both passes. The 21 short tasks, four open-ended tasks and seven high-effort tasks averaged 81.83, 80.96 and 81.85 tok/s respectively for tuned. Each native pass executed 210,960 expert blocks. The MLX reference executed zero native blocks.

The order was tuned, previous hybrid, vMLX, larger buffers, then the reverse. Each run started at 0% sampled GPU activity, recorded no system swap-outs and saw no competing benchmark worker in the periodic samples. The two large-buffer passes were adjacent. The results describe two warm passes on this Mac, without any claim about long-duration thermal behavior or app UI speed. The [earlier integration measurements](../README.md) had different background activity, so comparing those numbers directly to this round would exaggerate the speedup.

## What changed

The tuned profile combines three operations in the Oscilla hybrid engine.

1. The 2-bit and 3-bit routed gate/up kernels apply the gated activation before writing the result. This removes one dispatch and one temporary array on each of 48 layer visits per token. The same BF16 rounding points are preserved.
2. One SIMD group selects eight of 128 experts. Bias influences selection, ties go to the lowest index, and the selected scores are normalized without bias.
3. A single-token 4-bit affine kernel computes the packed attention input projections with eight rows per SIMD group. Output and vocabulary projections stay on the existing path in both final profiles.

The engine runs the C++ generation loop and the custom Metal operations. vMLX still loads the checkpoint and handles most of the remaining graph. This is an isolated text backend for this Inkling layout. The macOS app, general model loader, weights, cache format and number of layer passes are unchanged.

## Output checks

We repeated the capped train question separately on vMLX and tuned, keeping the original prompt and raising its output limit from 384 to 1,536 tokens. Both preserved the original 384-token prefix and returned the correct arrival time, **01:22**, with 787 identical tokens through stop. The [extended check](extended.json) is for correctness only. It is excluded from the main suite. The first process started at 84% sampled GPU utilization.

The [live audit](finalaudit.json) checked each final profile on a four-token request against the existing operations. Per profile, all 144 expert outputs, 144 sets of selected IDs and weights, and 312 attention input projections matched. The [wider audit](audit3.json) also exercised the two projection experiments omitted from the final profiles. The [router test](../../../tests/inkling_router.py) passed 68 synthetic cases, including ties and zero scores. The timed trials ran with the expensive operation checks disabled.

After selecting candidates, we wrote [10 additional prompts](../../../tests/inkling_holdout.py) and scored their visible answers against fixed strings after trimming surrounding whitespace. These cover arithmetic, Python slicing, calendar math, Spanish, extraction, ordering, bracket closure, a time rollover, SQL and retrieval. The [five tested paths](holdout.json) produced the same 1,153 tokens as the fresh MLX run and all scored **10/10**. Matching greedy tokens checks for changes on the measured inputs. General intelligence, sampling, vision and real tool execution were outside this test.

The last prompt used 1,529 input tokens. Peak MLX allocation reached **10.59 GB** with the tuned profile and **16.72 GB** with the larger buffers. Those extra 6.13 GB matter on a shared Mac. A separate large-buffer variant without the attention kernel saw 3.42 GB of system swap-outs during that test. The other four runs saw none. This was a single pass in fixed order, so we use it for output and memory checks, without ranking the engines by its timings.

## Short runs and selection

Each short run generated 517 tokens on a counting task and a Python request after warm-up. The [four-round comparison](validate.json) pooled 71.54 tok/s for vMLX, 78.20 for the prior hybrid, 78.84 for fused experts and routing with stride 12, and 79.32 for the same two kernels with stride 8 and larger buffers. The [two-round attention comparison](packed.json) pooled 78.41 for the prior hybrid, 79.88 for tuned and 80.67 for large-buffer. All short trials in these two comparisons started at 0% sampled GPU utilization and recorded zero swap-outs. Earlier exploratory sweeps and the interrupted run are excluded.

## Reproduction and limits

See the [build and reproduction commands](../../../Apps/InklingBench/README.md). The archived JSON files preserve the run order, options, timing and memory measurements, and digests for the binaries, configuration, fixtures and references. A fresh process loads the same two shards for each run. The previous hybrid and vMLX use a frozen build of `eb3227e`. The new profiles share a second binary. These comparisons measure the complete profiles. They cannot isolate the contribution of each kernel.

Each process excludes one warm-up. Decode throughput divides tokens after each first token by elapsed time after each first token, pooled across requests. Response times include prompt processing through final synchronization. They exclude loading, tokenization, UI and queue delays. First visible time measures the first ordinary token after the answer marker. Allocation is the MLX peak in decimal GB. It excludes other process memory and is distinct from the 8.90 GB model file size.

The native and OS Inference runners use a shared persistent `lockf -k` file. The earlier mix of persistent and deleting lock holders could allow two different files to have the same name. We observed this during a handoff, stopped our waiting jobs before they launched and ran the reported comparisons after the old holder finished. Sampling cannot exclude short-lived background work or guarantee the same performance on another Mac.

The local `scripts/check.sh --strict` run passed all seven stages, including the existing 4B and 14B regression checks. `scripts/check_inkling.sh` passed the C++ session and dispatch tests, four offline Python tests and standalone Metal compilation. The Metal 3.2 compiler reported three extension warnings for `if constexpr`. Both CLI profiles returned 323 for 17 × 19. These are quick integration checks. The longer engine test suite was outside this run.
