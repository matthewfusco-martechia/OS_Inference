# A complete final memory sample on the 8K read

**The fresh result passed its checks. The two-request comparison stopped before fallback.** The GPU was 99% busy when the supervisor checked admission for the second request. The ceiling was 15%. Neither the source of that reading nor fallback behavior can be inferred.

## What changed

[ExitSampling](../ExitSampling/README.md) lost the final sample 806 microseconds before a clean child exit. The question here was whether a separate diagnostic could retain a live sample through restoration of the allocator limit, under the original memory ceiling, sampling deadline and answer checks. The child reports completion over a dedicated descriptor after writing its result, and waits for the parent's acknowledgment. The parent verifies the response and observes a live process before releasing it. The [standard reader and fallback checks](../ProjectFallbackAudit/README.md) remain unchanged. Even keeping the same recycling limit involves diagnostic exchanges that may affect reuse.

A build attempt stopped on 16 system swap-ins. Twelve commands had verified exits. The thirteenth object was never used. A separate registration then passed 13 commands, six repeated native objects and 61 resource checks. The new diagnostic ran on an AC-powered Apple M5 Pro with 48 GiB and macOS 27.2. It used the frozen Qwen3-14B 4-bit serial baseline, the same 8,192 prepared IDs and the existing fixed 64-prediction and stop control. Both positions require zero reuse. Order was fresh then empty-archive recomputation, with a fresh admission check per process. We left other workloads alone.

| Observation | Fresh | Empty archive |
| --- | ---: | ---: |
| Model process started | Yes | No |
| Input IDs computed | 8,192 | Unrun |
| Prediction sequence, stop and active state | Match | Unrun |
| Original answer check | Correct | Unrun |
| Valid process samples | 14 | Unrun |
| Sampled process peak | 10,194,290,320 B | Unrun |
| MLX peak | 9,640,897,178 B | Unrun |
| GPU at admission | 0% across five readings | 99% at first reading |

The last sample came after restoration and 367.12 ms before the recorded child end. Neither system swap counter changed. The process estimate and the MLX peak are separate views with distinct 12 GiB limits. Their values cannot be added. The fresh child exited zero. The supervisor and wrapper exited 1. Independent review classified the two-position set as incomplete (code 2). One position was spent, with no missing terminal.

The earlier [startup diagnosis](../ExitSampling/README.md) stays on hold. The allocator control selected and restored the original limit. The cap arm did not run. No timing, causal memory saving, repeated-run reliability, fallback, migration, or broader quality claim is supported. Fresh input approval here says nothing about 32K retrieval.

## Reproduce the checks

Run `python3 -I -B -S replay.py` and `python3 -I -B -S test_replay.py` from this folder. The public record contains relative intervals and content-free aggregates. Each sample lists total resident, total wired, mapped resident, mapped wired and combined swapped-or-compressed bytes. The process estimate is the larger of total wired and total resident plus any excess of mapped wired over mapped resident. The 16 KiB page ranges describe different system categories that can overlap. The ranges before dispatch describe snapshots, not guaranteed available memory.

The public replay checks the disclosed measurements, deadline and classification. The original request, child output, token and cache data, setup logs and supervisor records stay private. The private review separately checked the exact predictions and state, order, exit acknowledgment, load readings, absence of a fallback launch and released queue. There was no app build or change to engine defaults.

## Handoff

Keep the failed admissions. A new comparison needs its own registration and evidence, one queue owner, the same controls and independent review of both positions. Confirm pressure after input verification and measure the interval between requests. Do not splice this result onto another trial or relax the GPU threshold. Keep the standard path available. Never substitute this diagnostic for the unmodified migration check.
