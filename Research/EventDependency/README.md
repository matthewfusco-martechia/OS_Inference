# Explicit Metal events still failed the first timing check

**Retire this adjacent-encoder timing design.** The first serial query
counter started 1,375 ticks before the normalization counter ended. The
predeclared rule requires a nonnegative gap. All four returned lists of
86 output digests matched the fixed reference. No comparison time, speed
gain or loss can be assigned to either schedule.

## Experiment

Could explicit signals and waits prevent the [earlier control
failure](../StageDependency/)? The [isolated query probe](../PairedCounters/)
had shown a negative gap with exact outputs. Here we added event
dependencies in both paths of the original two-layer synthetic workload.
We kept all five existing libraries. Each window used two 2,048-row chunks
and 68 dispatches. Each had eight existing dependencies plus 42 added
pairs, for 200 signal/wait pairs across the four windows. The order was
control, candidate, candidate, control. We required exact output
commitments, valid intervals on every dependency, complete monitoring
and lower elapsed time for the candidate in both orders.

The hardware was an AC-powered 48 GiB M5 Pro. The single host build
completed with nine guard readings and no compiler diagnostics.
Separate observation windows before the build and the comparison
each recorded 300 seconds with unchanged swap counters. At comparison
admission, CPU idle ranged from 94% to 100% and GPU activity was 0%.

## First failure

| Counter interval, translated to a common origin | Start | End |
| --- | ---: | ---: |
| Normalization | 0 | 422,792 |
| Query | 421,417 | 13,963,750 |

The checker stopped on the first edge. It withheld the final grant after
the child reported completion. The child exited 2 and was contained.
The supervisor and wrapper both exited 1. Two checks confirmed there
was no remaining child process. The independent rejection audit returned
zero. The acceptance reviewer never ran. The highest of 12 process
samples was 2,707,376,528 bytes (2.52 GiB). Coverage ended before the
last sample, so the peak for a completed run is unknown.

The 33,020-byte response included 22,096 bytes of per-window ledgers.
An independent diagnostic compared all 344 returned digests with the
[serial reference](../SerialAttention/). This result is limited to the
returned synthetic planes. It cannot establish internal cast equivalence,
simultaneous GPU arithmetic, a dependency violation in the actual data,
or model quality. No checkpoint or prompt was used.

## Reproduction and next decision

Run `python3 -I -B -S audit.py` and
`python3 -I -B -S -m unittest discover -s .` here. The replay recomputes
the translated interval test and the serial ledger commitment from 86
ordered digest strings. It checks the four recorded commitments against
that reference. The raw device capture and original binaries stay private.

A future design must confirm producer completion before submitting each
dependent block. Include any extra allocation, CPU submission, waiting,
double reads of the activations, synchronization and drain in both
orders. Keep every signed boundary check. Even a successful service
experiment would leave whole-request latency and correct completion at
8K and 32K to be measured independently.
