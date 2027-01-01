# A failed timestamp check in the serial control

**Hold the mixed projection and attention comparison.** The first two
stage intervals overlapped in the serial control. The checker rejected the
capture before it could establish a valid timing comparison. This result
does not establish a computation error or a GPU speedup.

## Question and conditions

Could overlapping projection work with attention pay for the second
logical read of the activations and all other costs? We required valid
timestamps for every dependency, exact frozen parameters and results,
a clean release and a repeatable win in both orders. The comparison used
two 2,048-row chunks through two synthetic layers on an AC-powered
M5 Pro with 48 GiB. The [activation check](../ActivationPeer/) qualified
only this fixture. Neither a document nor an inference model was loaded.

All three build steps exited zero. An initial attempt stopped before
registration after one additional system swap-in. It created no ticket
and launched no worker. A separate observation period restarted after
four swap-ins, then recorded 300.023738958 seconds of stable counters.
The next attempt passed the four load checks with 98–100% idle CPU
and 0% GPU reported at admission.

## What happened

The capture held four rows in control, candidate, candidate, control
order. All four reported the frozen parameter and output digests from
[the serial fixture](../SerialAttention/). The 10,924-byte payload remains
quarantined. The first failed dependency was normalization followed by
the query projection. Subtracting the same origin from both intervals
gives the following unmodified differences in device ticks.

| Stage | Start | End |
| --- | ---: | ---: |
| Normalization | 0 | 415,000 |
| Query projection | 413,750 | 13,836,583 |

The second start preceded the first end by 1,250 ticks. The strict rule
requires the predecessor to finish no later than the successor starts.
Do not adjust either timestamp. A stage interval alone cannot tell
us when the second encoder actually read its input.

The observer withheld final release. The worker exited 2 at the barrier,
the wrapper and supervisor exited 1, and the cleanup check returned
a permission error. Two empty process-group snapshots and a later
independent empty check do not turn the recorded containment failure
into a success. There was no acceptance exit. The rejection replay
exited zero because it reproduced the hold.

The partial maximum of 12 memory observations was 2,707,605,880 bytes
through 6.376356 seconds of sample age. The run lacks final memory
and swap coverage. No elapsed time, arithmetic pass, throughput, model
quality or whole-request improvement is credited.

## Next decision

Isolate normalization and the query projection using known signed inputs
and exact intermediate and final readback. Compare a CPU-waited control
with adjacent encoders under the same strict interval check. Keep this
failed comparison closed regardless of the diagnostic result.

## Reproduce the decision

From this directory run `python3 -I -B -S audit.py` and
`python3 -I -B -S -m unittest discover -s .`. The audit checks a
digest-pinned, redacted record and its published prerequisites. It
does not replay the private capture or start a device experiment.
