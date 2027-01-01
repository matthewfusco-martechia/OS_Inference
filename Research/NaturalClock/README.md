# Natural answer callback consistency

**Keep this supplemental check disabled pending review with actual output.** The original forced reader
checks that callback times agree with its reported first token, first visible
digit and decode rate. Could a complete natural panel pass with an impossible
visible answer clock? The existing [natural receipt check](../FitTransferRetry/receipts.py)
checks callback count, order and elapsed time. It does not compare those three
fields. A synthetic 56-token answer ended at 1.55 seconds yet reported its first
visible digit at 2.50 seconds. The original receipt and cache checks accepted
the resealed fixture.

## Acceptance and result

Use the same authenticated, immutable natural receipt immediately after
[the primary and cache checks](../FitTransferIntegrity/README.md) and before
advancing. Call `check(receipt)` from clock.py. Any exception requires a hold.
Retain the first failure and unrun suffix. No launcher or score adjustment is
included.

The [original callback tolerances](../../Review/Research/ProjectGeneratedHistory/review.py)
are below one nanosecond at the first callback and below two at the reconstructed
last callback. The [natural source](../FitTransferRetry/natural.py) appends EOS
before declining the callback. Its rate uses the actual number of intervals
through 151645. A four-field canonical answer therefore has 27 intervals and an
eight-field answer has 55. Preserve the observed first stop for controls.
A leading ASCII digit must become visible between its own callback and the next
one. Leading space tokens cannot supply that digit. This check neither decodes
the answer nor infers a missing stop.

Seven tests passed. Five altered synthetic panels passed the existing fixture
and failed this veto. They changed first visibility beyond EOS, changed first
token time, reused a 63-interval rate, suppressed the first digit timestamp or
omitted the rate. A synthetic 6/8 off and shadow sham remained a valid control.
Replacing the wrong off answer with a correct one failed the existing identity
check. No historical answers were copied.

## Scope and replay

The pinned [registration](../FitTransferRetry/registration.json) has seven
distinct prompt identities, each in off, shadow, fit order. The original
[provider and scorer](../FitTransfer/review.py) bind four project inputs with
a final LF and three others without it. The four project answers supply 16
fields and the two previously scored station answers supply 16. Only those
six fitted answers enter the retention denominator. The three sham rows add
zero. Keep the seven identities, tokenizer verification, original grading,
privacy, exact forced predictions, active state and all 21 forced rows before
natural replay unchanged.

From the repository root, run with Python 3.11 or newer.

```sh
python3 -I -B -S Research/NaturalClock/test_clock.py -v
```

The test also accepts `--root` pointing to the checkout. It reuses the
FitTransferIntegrity synthetic harness with pinned receipt functions and
substituted tokenizer, parent, answer, route and operand dependencies. The
fixture omits native clock fields by default. Tests populate them before
introducing each fault. These are consistency counterexamples only. No actual
tokenizer, prompts, held-out inputs or device observations were used. The
independent native stop witness, executable identity, external custody and
supervisor checks remain necessary. No timing, accuracy or launch credit.
