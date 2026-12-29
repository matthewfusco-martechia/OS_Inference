# Host submission bound for compile-02

**Keep the original verdict unresolved.** In both diagnostics, the observed library and pipeline setup finished before the earliest recorded follow-up commit stamp. This ordering requires only the CPU clock. It gives no GPU overlap estimate and no measured speedup.

## Replay

From project-cycle2, with Python 3.10+ and the original public archives available, run

```sh
R=Research/ProjectFollowUpSubmission
python3 -I -B -S "$R/test_bound.py" -v
python3 -I -B -S "$R/bound.py"
# Optional identical sealed copy, containing plan.json, rows.jsonl and seal.sha256
python3 -I -B -S "$R/bound.py" "$DATA"
```

[bound.py](bound.py) pins the original instrumenter, trace header and replay script, reruns the [original verifier](../ProjectFollowUpCompile/follow.py#L173) on [compile-02](../../docs/prefill/project-cycle2/evidence/compile-02/index.json), and checks the full published verified report by default. It accepts only this study's exact plan and evidence SHA-256 values. Both input choices produce stdout SHA-256 6ce6bdfb7002bf10f7121fadea278cdd5ee1ae406830dade6068a43943a9a9a9. No SDK, binary or model is needed.

## What the host saw

Times are milliseconds. The first and last diagnostics ran in separate processes, with uninstrumented stock between them at **168.595292 ms** to visible text. The middle observation supplies no submission timestamps.

| Measure | First | Last | First minus last |
|---|---:|---:|---:|
| Follow-up to first non-whitespace callback | 439.108959 | 174.406416 | 264.702543 |
| Graph mark to earliest commit stamp | 265.679791 | 1.643542 | 264.036249 |
| Creation interval union before that stamp | 265.017791 | 1.201333 | 263.816458 |
| Direct calls excluding source assembly | 264.815084 | 1.033000 | 263.782084 |
| Of those, 32-row NAX family | 169.264208 | 0.303541 | 168.960667 |
| Split K | 64.768834 | 0.486043 | 64.282791 |
| Split accumulation | 30.782042 | 0.243416 | 30.538626 |

The last setup end preceded the earliest stamp by 175,500 ns and 85,500 ns. Setup intersects the union of all 69 recorded submission-to-callback envelopes for **zero nanoseconds** in each diagnostic. These envelopes cover 170.321625 and 170.643833 ms inside prediction, including queueing, driver waits, work and callback latency. They overlap one another. Neither their union nor their sum measures device execution.

[stage.py](../ProjectFollowUpCompile/stage.py#L75) inserts a host timestamp immediately before commit and [Trace.h](../ProjectFollowUpCompile/Trace.h#L58) records entry to the existing completion handler. The pinned MLX Swift 7ede4fd6 Metal backend device.cpp lines 424–437 increments the counter on dispatch. Lines 525–586 permit waits and signals even on a buffer with no counted dispatch. Each diagnostic has 967 counted dispatches in 40 buffers and 29 additional zero-count buffers. All 69 callbacks reported success. Of the zero-count buffers, 10 in the first and 19 in the last had equal nonzero GPU stamps. All remain incomplete under the original rule. A synchronous per-command wait would perturb the workload without establishing a more precise interval for an event-only buffer.

The check uses the minimum of all CPU submission stamps, regardless of reservation, callback or execution order. It clips unions to graph through prediction and counts nested source creation only once. Direct calls include the driver source API inside a unique builder and function/pipeline calls. A source call can include disk, cache, scheduling or driver time. The bound is confined to the recorded follow-up commands. It cannot exclude earlier or unrelated GPU work.

The 263.782084 ms direct difference exceeds the historical 124.070542 ms shortfall numerically. Moving setup earlier could merely transfer the expense to startup. Independent process order, cache state and instrumentation confound causation. The [priming prerequisite](../ProjectPipelinePriming/gate.py#L68) stays closed, the original aligned miss stands, and no retry or release follows. This is one 26-row BF16 follow-up with 16,388 reused IDs. It gives **no credit** toward either 8,192 or 32,704 zero-reuse first reads.
