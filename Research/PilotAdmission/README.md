# M5 Pro pilot 02 stopped before inference

The [development revision under test](https://github.com/matthewfusco-martechia/OS_Inference/commit/ef7d43acf6b9570437d91836b35a3cc4a159a8a4) built successfully. This check asks whether the new checkout can reproduce all 64 predictions and all 8,255 active rows of the pinned 8,192-ID Qwen3-14B 4-bit control, first from scratch and then by full recomputation after an empty archive. Both routes must reuse zero tokens. This is a migration check. MLX runtime failover needs its own test.

## What ran

The serial Release build passed its command, source, object and link checks. Under the exclusive supervisor on AC, all four initial checks met the CPU idle minimum of 65% on each sample, GPU maximum of 15%, and unchanged system swap counters. Reported charge was 71% and available system memory was 75% at both ends of the window.

| Check | CPU idle (%) | GPU busy (%) | Swap-in change (pages) | Swap-out change (pages) |
| --- | --- | ---: | ---: | ---: |
| 1 | 94, 93 | 0 | 0 | 0 |
| 2 | 86, 92 | 0 | 0 | 0 |
| 3 | 92, 94 | 0 | 0 | 0 |
| 4 | 94, 94 | 0 | 0 | 0 |
| Final check after input verification | 92, 94 | 0 | 0 | +4,268 |

The final input digest matched. The last load check found 4,268 additional swap-out pages. At 16,384 bytes per page that represents 66.6875 MiB of system-wide paging. The counter cannot identify the responsible process. The earlier resource snapshot inside the collector recorded no change. The additional check caught the change before dispatch.

## Decision

The supervisor and outer process exited 1. The independently verified terminal records one spent position, **zero inference launches** and an unrun fallback. There is no model peak, latency, quality or migration result. The earlier four clean samples cannot override this refusal.

Keep the registration closed. Before a new pair, verify the original inputs and rollback copy, and measure both counters across the checkpoint read under the same lock. Keep all collector checks in place. A successful precheck alone cannot establish equivalence or authorize a release.
