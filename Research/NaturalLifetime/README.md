# Keeping a natural completion tied to its supervisor exit

**Use the stricter check in offline rehearsals. Hold the live transfer.** This study changes no scorer, answer, execution path or benchmark result. Its parent is `ce6405a`. All fixtures are synthetic.

## Failure and decision

A receiver can finish its even journal while the separate delivery acknowledgement is missing. In the earlier callback rehearsal an acknowledgement that simply echoed the bytes let the owner advance twice and save zero independent anchors. An intact local journal could then be mistaken for confirmation. This was a constructed failure. No physical observation was reassigned.

The test now makes the same callback return the same bytes and omit the durable write. The owner stops after the first claim. It also stops if a callback changes a packet after primary verification, loses a prior delivery, changes the witness or contradicts the recorded process exit. Each case must prevent another claim. A separate negative control shows that the receiver alone can accept an otherwise consistent packet with a contradictory direct exit.

## Procedure

1. [lifetime.py](lifetime.py) keeps one owner across claim, durable precommit, simulated measurement, supervisor exit, independent verification and delivery. A changed claim, unconfirmed write or missing terminal stops the sequence.
2. [tail.py](tail.py) links the [receiver](../NaturalReceiver/README.md) and [event checks](../NaturalEvents/README.md) to the same synthetic stdout, load observations and terminal. The outer digest stands in for a terminal only in this fixture.
3. Before moving on, reopen the entire stored acknowledgement prefix and compare each position, outer receipt, previous delivery and current delivery. Restoration checks an externally supplied count, retained packets and every journal entry. Its result never authorizes a launch.

Run the following from this directory.

```sh
python3 -I -B -S -m unittest discover -s .
```

The 28 tests include a complete 21-position rehearsal with 42 journal records and 21 independent acknowledgement files. Those records are precommits and deliveries. They contain no 32K model measurements. The fixture checks 28- and 30-event sequences and never opens the reserved inputs.

## Handoff

Local directories in one process cannot establish independent custody. A real receiver must authenticate the producer, build, challenges, complete primary records and external terminal. The last acknowledged position must come from another trusted owner. Keep any crash between durable delivery and acknowledgement on hold. Never resume from a count inferred from the receiver itself.

Preserve the existing order of all 21 forced comparisons before 21 natural completions across seven identities. Require exact active state where applicable, unchanged scoring, all 32 fields, six complete transfer answers, and no loss on any prior correct answer. Keep rejected controls and the separate wrong-digit diagnosis. No completion or device slot has been consumed by this study.
