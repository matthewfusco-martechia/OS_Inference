# Checking natural completions across three records

**Decision. Keep the device study on hold.** Twenty-one synthetic positions now pass the same journal and event readers with the collector's receipt shape. The test rejects six ways to substitute the wrong predecessor. No question was scored. These results cannot establish 32K retrieval accuracy or a performance improvement.

## Why three checks matter

[The earlier rehearsal](../NaturalLifetime/README.md) used a synthetic receipt containing a terminal field equal to the outer digest. In the [collector](../FitTransferRetry/receipts.py) the terminal identifies the serialized receipt itself. A successful receipt has exactly the attempt, result and trace. The supervisor subsequently commits that terminal. Using the example's rule for an actual result would reject a correctly shaped receipt.

| Record | Prior identity | What the next record commits |
| --- | --- | --- |
| Primary | Binding or prior receipt | The expected attempt marker and the exact receipt bytes |
| Supervisor | Build record or prior outer record | The claimed position, combined supervisor output, log and receipt terminal |
| Independent receiver | Receiver origin or prior delivery | The prior delivery, challenge and attempt before execution, then the observed frame and delivery |

The combined output of the supervisor and the native worker's stdout have separate digests. [seam.py](seam.py) keeps all five packet components unchanged. It checks the primary marker, receipt shape, action, outer claim, notice and log against separately retained evidence, then replays [event checks](../NaturalEvents/README.md) and the [receiver history](../NaturalReceiver/README.md) for every prefix. The independently checked plan must supply the expected marker at each step. This adapter never grades an answer, admits a worker or authorizes another attempt.

## What failed and what passed

* A correctly linked three-field receipt passed receiver replay. The old fixture-specific check failed because it expected a terminal field.
* We replaced each predecessor in turn with either of the other two, then recomputed all downstream synthetic records. Receiver-only replay accepted the four substitutions involving the primary or supervisor. The independent marker and outer claim checks rejected all four. Precommit verification rejected both substitutions involving the receiver.
* Each crossed second position kept the first acknowledgement and the second pending journal entry. None produced a second delivery or a third attempt. A separate failure after delivery but before durable acknowledgement also stopped the chain. Reopening the same owner for execution failed.
* A second fixture exposed a framing difference. All 21 original synthetic outputs lacked the newline required by the intended Swift frame writer. Receiver replay accepted those bytes. The combined check now rejects them. Fresh synthetic serializations with a final newline produced 21 frames of 1,376 bytes, preserving each 1,304-byte native payload. No captured output was normalized.
* The complete synthetic case checked a 28-event first log and 30-event later logs through 21 positions, 42 journal entries and 21 acknowledgements. It reopened the journal for independent readback. This exercises a single process with test callbacks.

## Replay and next decision

Run in this directory with Python 3.10 or later from a writable checkout. The synthetic journal tests use temporary directories inside the adjacent NaturalLifetime study.

~~~sh
python3 -I -B -S -m unittest discover -s .
~~~

The packet-level reader accepts the broader replay format for diagnosis. Use the combined audit to enforce the narrower producer contract. The live owner still needs an independently witnessed precommit and custody across process exit, interruption and restart. The actual forced barrier, source and binary identity, tokenization, load checks and primary answer validation remain separate requirements. Keep the held-out cases sealed. The physical decision still requires all 21 fixed observations before 21 natural completions on seven matched inputs, no lost correct answer, all 32 fields and six complete transfer answers. The 42 observations reuse inputs and cannot be counted as independent questions.
