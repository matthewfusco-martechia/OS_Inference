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

## Pilot 03 launched and stopped on swap-in

A [newly qualified checkout](https://github.com/matthewfusco-martechia/OS_Inference/commit/1a43fc31c84dff546f1f70a55cc27c6b623b23e9) kept the same engine and the same two-request acceptance criteria. The new build passed seven command checks, covering six native objects and 20 external objects. This time a separate full verification of the ten checkpoint inputs under the exclusive supervisor showed no change to either swap counter. At dispatch the two CPU idle readings were both 97% and the GPU was idle.

**Hold migration.** The first request started. The system then recorded four swap-ins (64 KiB) and no swap-outs. The guard ended the attempt 5.552 seconds after launch. The child exited with signal 9. The supervisor, independent outer process and receipt review all reported failure. There was no result event. The empty-archive request remains unrun. Keep the first position spent and the stopped pair out of all response-time and correctness comparisons.

Five complete observations cover the interrupted interval. The first was at 1.042430 seconds and the largest gap was 1.042430 seconds including launch and exit. The maximum sampled footprint was 9,786,000,320 bytes (9.11 GiB). All five process samples reported zero swapped or compressed bytes in the total row. System counters alone cannot attribute the four pages to Qwen. A partial run cannot establish the peak for a completed request or give memory headroom for another task.

[Redacted evidence](pilot03.json) uses observation time in microseconds from launch, total resident bytes, total wired bytes, mapped resident bytes and mapped wired bytes, in that order. The [offline check](check_03.py) reconstructs each estimate and the gaps from these aggregates. It cannot reauthenticate omitted private data. Run the following commands from this folder.

~~~sh
python3 -I -B -S check_03.py
python3 -I -B -S test_03.py
~~~

Keep the no-swap rule intact. Check how often the same counters move without an inference process and wait for a sustained quiet interval before considering a separate registration.
