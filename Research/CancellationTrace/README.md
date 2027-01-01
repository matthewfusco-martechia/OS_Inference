# Cancelling a result before it can be committed

The first worker refused startup. Both compiler steps had already succeeded in a separate run. The second, independently built worker records a fixed numeric code at the first failed startup check.

| M5 Pro on AC | Worker exit | Supervisor exit | Wrapper exit | From launch to observed wait |
| --- | ---: | ---: | ---: | ---: |
| Initial run | 2 | 1 | 1 | 273.900 ms |
| Diagnostic run | 24 | 1 | 1 | 624.512 ms |

**Hold cancellation behavior.** The diagnostic reported exit 24, an unexpected environment entry during startup. The launcher passed an explicit empty environment. The same predicate runs multiple times, so this identifies neither the source of the entry nor whether the Python interpreter had initialized. The first run remains a separate, unclassified refusal. Neither run reached the dummy scorer. Next, distinguish the first failing stage without recording environment names or values, filtering entries or relaxing the check.

See the [observations](observed.json) for separate build and worker records. Each program was admitted once after an independent check of the binary, dependencies and signature. The direct waits found no surviving process group. Swap counts stayed fixed within each recorded action. The shared supervisor used the generic error “compile failed” when the first worker exited nonzero. The command records show a single executable and no compiler in that step. A successful offline review of a failure means that the failure was recorded accurately. No delay in this table measures model inference.

## What the probe exercises

The [scoring interface](../ScoringBridge/README.md) checks cancellation before accepting an answer. A scorer can still finish after the user cancels. This experiment places that race inside one Swift task so the sequence can be checked without sleeps.

1. A [Swift task](Probe.swift.in) enters the C bridge and submits a fixed 24-field dummy record. There is no model or input text.
2. The [dummy scorer](Probe.c.in) checks the record and asks that same task to cancel itself. The handler must run on the calling thread. It asks for cancellation while the scorer still owns the Python references. An attempt to release them early must fail.
3. The scorer returns a late `True`. A counter checks that the final transition to success was attempted. Cancellation must prevent that transition from succeeding.
4. After return, the owner releases both tracked objects exactly once, clears the three stored references and refuses a repeated retirement or commit. The Swift task must still be cancelled.

The initial worker returns zero only after the complete denial trace. Exit 2 means startup failed. Exit 3 means one or more of the behavior checks failed. The statement about each internal step depends on the fixed program and its exit conditions. The outer process independently observes only the worker, elapsed time, files and terminal status.

## How to reproduce the source checks

Use Python 3.11 or later in this directory.

```sh
python3 -I -B -S -m unittest discover -s . -v
```

[stage.py](stage.py) reconstructs the disabled baseline from the published C and header files. [adapter.py](adapter.py) produces the separate synthetic version in memory and reverses the changes. Tests use example path strings. The local experiment used dedicated private paths, so the final source digest differs from that example. Supplying the local path strings separately reproduced all four compiler inputs byte for byte. The [identity checks](seal.c.in) compare the image against a separately retained post-link digest, check the two private directories, and verify the original framework identity. No executable, retained approval, installer, private paths or runtime launcher is included here.

## Diagnostic version

[classify.py](classify.py) inserts first-failure reporting into the isolated fixture. It preserves short-circuit evaluation. It accepts only the two fixed path suffixes and an empty launch environment. It cannot approve an image or run a process. [The mapping](statuses.json) applies to a directly observed normal worker exit. A timeout, missing wait, signal, wrapper code, unmapped value or loader failure remains inconclusive. Repeated checks have the same numeric code. The tests independently remove the wrappers and compare all four files to the original version generated for those same paths. This source projection also reproduced the second set of compiler inputs exactly. The public evidence tests check consistency of the summary. The raw private receipts stay outside this repository.

## Decision limits

This case concerns one synchronous callback in one process. Cross-thread cancellation, withdrawal by another user, a successful real score, a second client, chat response time and the end-to-end prefix comparison each require separate evidence. Preserve the standard reader and the original startup refusal on the real scoring path.
