# When does the cancellation worker first see an environment entry?

**Hold this synthetic worker.** Code 216 means an environment entry was already present at the application constructor. The check ran before the authored Swift entry guard and the bridge’s Python initialization. The launcher supplied an empty environment. This observation cannot distinguish launcher behavior from initialization of linked libraries. No content was recorded. No scorer ran and cancellation remains unverified. Do not repeat this spent attempt or weaken its checks.

The [previous check](../CancellationTrace/README.md) returned code 24. Its launcher passed an empty environment, and one of several startup checks saw an entry. That result did not identify the stage. Both earlier attempts remain refusals.

## What the worker can observe

The [adapter](adapter.py) reconstructs the previous synthetic worker and inserts a presence check at each new boundary. A single atomic variable retains the first failure. Each check reads whether the current environment vector has a first entry. It does not copy, log, filter or unset entries. The C constructor runs before user main but may follow initialization of linked libraries. The first Swift check runs at the first authored statement in the asynchronous main function.

| Direct worker exit | Meaning |
| --- | --- |
| 215 | Missing constructor observation |
| 216 | An entry was present in the application constructor |
| 217 | First authored Swift statement |
| 218–219 | Initial and subsequent pre-Python context checks |
| 220–221 | Before and after Python preinitialization |
| 222–223 | Before and after interpreter initialization |
| 224 | Final startup context after runtime checks and GIL release |

The [earlier map](../CancellationTrace/statuses.json) still governs the other codes. Only a direct, normal worker exit is interpretable. Missing receipts, an unexpected loader error, a timeout or a signal keep the result on hold. A code cannot identify the writer or establish the cause of an earlier refusal.

## Evidence

On the M5 Pro, both compiler steps returned zero with 15 successful guards. The runtime worker returned **216** after 152.035 ms from start to observed wait. The supervisor returned 1 and the separate wrapper returned 1. There were 6 successful runtime guards. AC power was present and swap counters stayed unchanged within each action.

The two compiler steps, program signatures, dependencies, initializer address and calls were checked before the one runtime action. The Mach-O initializer table pointed to the expected C constructor. The runtime check used an empty launch environment, no arguments beyond the program path, separate output streams and a five-second timeout. The worker had no surviving process group. No model weights, private answer, live scorer or application changes entered either action. The elapsed interval includes supervision. It measures no model latency.

## Offline replay

Run the following in this directory with Python 3.11 or newer.

```sh
python3 -I -B -S -m unittest discover -s . -v
python3 -I -B -S review.py
```

The static tests remove every new hook and compare the four source files against the preceding generation with the new paths substituted. They check startup order, cleanup and the status map. Supplying the private path strings separately reproduced all four compiler inputs exactly. [review.py](review.py) checks the [public summary](observed.json) alongside the preceding results. It cannot reconstruct the private process evidence or launch another worker. The [actual bridge](../ScoringBridge/README.md) stays disabled.
