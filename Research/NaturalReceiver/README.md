# Receiver records for the 32K natural completion study

**Hold device use.** The first natural observation has no prior natural packets to check. A verifier that checks only completed packets can accept an empty history without establishing the origin of its receiver. This study tests the additional evidence needed at that boundary, at each delivery and across a process interruption.

The [original natural scorer](../FitTransferRetry/README.md), [active state checks](../FitTransferIntegrity/README.md), [clock check](../NaturalClock/README.md) and [native stop observer](../NaturalEnd/README.md) retain their existing roles. Nothing here opens an evaluation input or measures a model. The study has no command path into the engine.

## Hypothesis and acceptance criteria

An empty receiver must start at the authenticated genesis. Each expected marker and unique 32-byte challenge must have one recorded commitment before the corresponding delivery. The new delivery has to extend the same history by exactly one position. Reject a stale prefix, missing acknowledgment, crossed source, extra token, incomplete reservation or absent receiver evidence. A wrong answer or an interrupted observation still consumes the position in the primary study. Preserve both the recorded failure and the unrun suffix.

The secondary snapshot contains the following evidence.

1. The caller supplies independently retained identities for the natural build, receiver genesis, source, executable and the sealed set of 21 forced rows. The test uses 64 token IDs per forced row. The receiver binds the whole set, including rows the natural run has yet to reach.
2. Each precommit covers its position, previous delivery digest, marker digest and challenge. A new natural packet carries the original outer record, marker, receipt, telemetry and output. A separate 1,376-byte frame binds the commitment and output to the native stop words. The delivery binds all of those artifacts and a separate native witness. The verifier replays every position from the start using immutable bytes.
3. The synthetic writer opens a private directory under an exclusive lock, writes each phase to a new file with exclusive creation and syncs and rereads the records. Each record stores a digest of the expected payload and a link to its predecessor. Reopening requires the exact independently supplied, closed history. An odd entry count cannot resume. A detected error during a step leaves a stop marker when storage permits.

## Results

| Check | Outcome |
|---|---|
| Complete synthetic sequence | Reopened at each position. All 21 deliveries matched the 42 journal entries. A 22nd position was refused. |
| Zero history | Rejected missing forced rows, an edited future row and an orphan delivery. |
| Forced process exit after commitment | A child exited with status 17. Reopening rejected the prior closed history, the longer claimed history and the incomplete pair. |
| Missing delivery acknowledgment | The writer recorded a stop even with both entries present. |
| Crossed frames, repeated challenge, changed receipt and extra native row | Each stopped verification. |

The factors of two represent different things. This rehearsal records one precommit and one delivery per natural position. The planned evaluation still requires all 21 forced observations before 21 natural observations across seven identities. These are repeated model conditions. None of the 42 model observations was collected in this rehearsal.

## Reproduce

From this directory on macOS or Linux, run Python 3.10 or later.

```sh
python3 -I -B -S test_receiver.py
python3 -I -B -S test_commit.py
```

The first suite uses eight synthetic transport checks. The second uses 18 tests, including a separate process that exits during a temporary reservation. The tests generate their own temporary data. The source modules expose no running service. They give no launch permission or score credit.

## Remaining decision

This replay receives both snapshots in advance. It proves ordering inside the rehearsal only. It cannot authenticate its own caller, prove issuance time on a physical run, or recover evidence after hostile storage rollback. It assumes an independent, up-to-date copy of the trusted history, one writer, a local filesystem with working locks and a protected directory. A failed disk write, lost anchor or missing reservation directory requires a hold. No new trial can repair a spent one.

Before a real run, bind the actual receiver, toolchain, model, input and tokenization evidence to a separate reviewed build. Require the authenticated primary sequence through all 21 forced results, its seal and the natural assembly before position zero. Check the marker returned by that exact primary sequence. Have the independent writer confirm durable precommit before measurement, then compare both channels, natural clock and active state before the next position. Keep reserved inputs sealed until the candidate and scoring rules are frozen.
