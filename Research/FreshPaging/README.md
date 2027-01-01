# Fresh 8K request stopped on system paging

**Hold.** One request started. No answer completed, the empty-archive fallback never launched and the planned observation between requests never began. Preserve the earlier [correct fresh request and separate GPU refusal](../FallbackAdmission/README.md) independently.

## Decision

We wanted to see whether the original allocator limit could complete the two-request control and whether GPU activity returned between the two requests. We added one diagnostic observation interval after a verified fresh read. Entry still required the original admission and [answer checks](../ProjectFallbackAudit/README.md), AC power, the exclusive queue, unchanged swap counters and separate 12 GiB limits on the process estimate and MLX. Correctness requires matching predictions through stop, active state and independent answer scoring for each request. Neither a partial run nor a cross-run pair qualifies.

The separate build completed 13 commands and 61 guard checks. We used a 48 GiB M5 Pro on AC with Qwen3-14B 4-bit, the serial reader, 8,192 prepared input IDs and zero requested reuse. The diagnostic read and selected the existing recycling limit. There was no new allocator cap. The four load checks and the final prelaunch check observed 96–99% CPU idle and 0% GPU. Unrelated workloads remained undisturbed.

| Observation | Result |
| --- | ---: |
| Process samples recorded before stop | 9 |
| First and last sample end after launch | 1.053476042 s and 8.521422084 s |
| Largest sampled process estimate | 10,166,076,376 bytes (9.47 GiB) |
| Combined swapped or compressed bytes reported in each process sample | 0 |
| System swap-in and swap-out deltas in pages | +36 and 0 |
| Verified MLX peak, answer and active state | Unavailable |

The trace reached the pre-generation marker. No audit or restoration marker arrived. The collecting process stopped the child, recorded exit −9, and reported a swap refusal at position zero. The supervisor and wrapper exited 1. Independent verification exited zero for the **refusal record** only. The reported postflight status does not imply that generation finished. The last sample ended 768,643,416 ns before the cleanup timestamp. This interval does not locate the paging event. The system counts cannot identify the process responsible.

The highest sample is a lower bound on the maximum of this estimator. Process samples and system paging measure different things. A partial sequence below 12 GiB cannot qualify either memory budget. There is no time to first token, speed, cache-hit, reliability or answer-quality result. A separate earlier success cannot fill the missing row.

## Reproduce the public check

Run `python3 -I -B -S replay.py` and `python3 -I -B -S -m unittest discover -s .` here. The aggregate records sample start and end in relative nanoseconds, then resident, wired, mapped resident, mapped wired and combined swapped or compressed bytes. The estimate takes the larger of total wired or resident plus any excess of mapped wired over mapped resident. Wired page pairs are system readings immediately before input verification, after it and at final prelaunch. They are neither a process attribution nor available capacity.

The replay checks the fixed aggregate and classification. Private review independently bound the attempt to its build, observer, phase records, terminal, supervisor, independent result replay and released queue. Raw outputs, private inputs and device records stay outside this repository.

## Next decision

Keep this trial spent. Investigate a measurable reduction in live scratch or a materially different memory state before another full request. Preserve the original load, paging and memory limits, fallback and standard reader. Require a new registration and both positions under a single owner. The unchanged-project reuse study and stock migration remain unqualified.
