# How early must the edited 32K service save memory?

**Start by the third chunk to target 64 MiB less sampled process memory in both marked runs.** For the same reduction in the MLX lifetime high, start by the fourth. A last-chunk-only change fails both screens on at least one recording. Keep the unsplit reader.

This analysis uses the two marked launches in the [five-process edited 32K replay](../../Review/docs/prefill/project-cycle2/evidence/rch-32704-03/verified.json). It evaluates one change at a time assuming all earlier readings stay unchanged. It cannot predict the timing or magnitude of a future peak. The loaded workload uses an existing archive. These results give no fresh-prompt latency or accuracy credit.

| Marked launch in order | Sweeps wholly inside B / all | Process peak chunk | First MLX peak chunk | Chunks with a sample above the process target | Latest possible start for process / MLX |
| --- | ---: | ---: | ---: | --- | --- |
| First | 35 / 101 | 7 | 6 | 7, 8 | 7 / 4 |
| Second | 36 / 100 | 8 | 6 | 3, 4, 5, 6, 7, 8 | 3 / 4 |

Each target is the corresponding launch's original peak minus 64 MiB. Numbers start at one. In the second marked launch the highest process observation before chunk 4 was only 24.20 MiB below the final peak. In both launches the recorded MLX high before chunk 5 was only 40.44 MiB below the final allocator peak. Equality with the target is sufficient.

[The calculator](window.py) checks the sealed index, complete file inventory, raw counters, evaluation markers and derived summaries. It includes a sweep inside a chunk only if the entire collection interval lies strictly within its two boundaries. Other sweeps still count toward the full process peak and earlier observations can still rule out a late intervention. None outside the eight chunks exceeded the process target. Each of the 16 chunk maxima included the same 8,303,869,952-byte adjustment for mapped pages. This adjustment is already part of the process estimate. Adding it again or summing the process and MLX peaks would double count memory.

All 1,600 forced predictions matched the original controls. Three wrong agent answers remained wrong. Chat quality was unscored. Before considering a memory change, compare both launch orders, every modified operand, original predictions, active state, admission, process, RSS and MLX peaks and time to completion. Keep the original failure records and fallbacks.

Reproduce from this directory with Python 3.10 or later. No model or GPU is needed.

~~~sh
python3 -I -B -S window.py
python3 -I -B -S test_window.py
~~~
