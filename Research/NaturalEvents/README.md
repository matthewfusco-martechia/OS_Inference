# Checking the admission and exit records for 32K natural answers

**Decision — retain the extra check for offline verification. Device qualification remains on hold.** The primary scorer and required answers are unchanged. This study measures no accuracy, speed or memory improvement.

## What failed

At parent `824b5fd`, we tested a supplemental review of saved observations with synthetic events. The review compared aggregate counts, memory estimates, the final load reading, stdout and the reap. It could miss a contradiction between an earlier direct exit and the successful reap. It also accepted a missing initial load window, reordered exit records, a changed capture digest and an extra drain event. We substituted a fixed memory estimator and a successful admission function to isolate event ordering. These tests identify a gap in that review. They provide no evidence that a physical run bypassed admission.

## What the new check adds

[check.py](check.py) works on the same authenticated events, trace, stdout and terminal as the original review. The caller separately retains and authenticates the raw four-sample load file. A missing input or any failure stops verification before admitting the next position.

- Check both reserve readings, four timed CPU pairs, all GPU samples, unchanged paging counters, the load file digest and the final prelaunch load.
- Require each observed footprint in order, with its power and paging guard. One extra power check is permitted when a timeout encounters an exiting process.
- Require a successful direct exit, matching captured output, group check, successful reap, output digest, final reserve and terminal in order. Reject additional records.

The expected control key must come from the reviewed producer. `control09` describes the historical shape. `control52` is the proposed successor key. Never infer the key from incoming evidence or retry with another key on failure.

## Results and reproduction

Run with Python 3.10 or later from this directory.

```sh
python3 -I -B -S test_events.py
python3 -I -B -S ../NaturalClock/test_clock.py
python3 -I -B -S ../NaturalReceiver/test_receiver.py
python3 -I -B -S ../NaturalReceiver/test_commit.py
```

All 25 event tests and 33 neighboring clock and receiver tests passed. The event tests cover missing and duplicate events at every position, low CPU idle, high GPU load, both paging counters, invalid timestamps, inconsistent output digests, Boolean exits and crossed control keys. The two valid example logs have 28 and 30 events. A separate local replay checked both lengths using the retained observer and capture methods with synthetic sensors, then repeated the check under the proposed key substitution. The original producer and its private records are excluded from the public fixture. The successor has not run.

## Next decision

Check the exact event stream from the reviewed successor before attaching this veto to [natural delivery](../NaturalReceiver/README.md). The owner must authenticate the load file against the action and time window, preserve the original memory estimators, verify containment and check the actual terminal and external exits independently. This function cannot prove provenance or detect an omitted action on its own. It grants no launch or score.

Keep the [fixed-position barrier](../FitTransferRetry/README.md), [answer and cache checks](../FitTransferIntegrity/README.md) and [natural clock](../NaturalClock/README.md). Require all 21 fixed-length comparisons across seven identities before the 21 natural completions. Preserve any failing position and the unrun remainder. No device observations were collected for this study. The engine, MLX fallback, sealed inputs and release branch are unchanged.
