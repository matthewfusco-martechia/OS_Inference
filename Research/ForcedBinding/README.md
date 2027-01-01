# Verify the first 32K request before capture

**Hold live evaluation.** The offline replay completed one synthetic handoff. No model observations have been collected for [fit-transfer-02](../FitTransferRetry/README.md) here.

## Why check the first request?

The previous experiment [stopped during a shadow control](../FitTransferHold/README.md). The retry starts a fresh sequence. At the first fixed-length position there are no prior predictions to compare. A correct registration on its own cannot establish which bytes a collector would receive, or which outer action requested them.

The hypothesis is that a changed request can be rejected before the first inner capture marker. The owner must preserve one independent copy of its commitment and check the currently regenerated inputs at the point of use. An interrupted handoff must stay spent after consumption begins. The study accepts no new model answer on the strength of this check.

## What is connected

1. [The commitment](binding.py) joins the previous supervisor digest and the fresh request number to the trusted subject, build and registration. It is a consistency check. Its caller must independently authenticate those values.
2. [The retention code](retention.py) uses the existing [receiver record primitives](../NaturalReceiver/records.py) for exclusive creation, synchronization and readback. It stores identifiers and digests. The other custodian retains its own digest. A submitted digest alone cannot stand in for that record.
3. The independently retained outer claim must precede consumption and prevent a second attempt. The local spent marker and the external consumed marker are separate writes. If execution stops between them and the local marker is rolled back, the two inner stores alone cannot distinguish that attempt from an unused handoff. Hold the position if the outer history is missing or uncertain.
4. The first-position callback requires a pending registration. It compares the current seven owner requests with the ordered input map from the [existing verifier](../FitTransferRetry/verify.py), including line endings. It rechecks tokenizer and registration identity after the last read. Keep the original capture-time verification as well.

## Replay

From this directory, use Python 3.11 or newer on macOS or Linux.

```sh
python3 -I -B -S -m unittest discover -s . -v
```

The original 30 checks in [test_binding.py](test_binding.py) use generated lists of 32,704 repeated token IDs, fake parents and disposable private directories. They exercise the original public input verifier with those substitutes. The tests change each owner input, introduce line-ending drift even when the synthetic digests agree, replace the tokenizer during the last read and alter the plan. They also check a crossed submission, torn records, an interrupted handoff, a replay after deleting the local spent marker, and unsafe or replaced directories. No real tokenizer, weights, supervisor or held-out prompts enter these checks.

[One additional regression](test_interruption.py) interrupts just before the external marker is written and removes only the synthetic local spent marker. Both inner stores then contain the same files and bytes as before consumption. The separately retained outer marker rejects a duplicate claim before another handoff. All three directories are simulated under one account.

## What remains open

The two test directories run under one user. They cannot establish independent physical custody, protect against rollback of both stores or prove when external evidence was recorded. The live coordinator must authenticate separate custodians, the current eligible request, the previous action, all code and input identities, and the exclusive device lock. Retire refused request numbers even when an outer admission refusal leaves the trial position unclaimed. The callback must run before the inner marker and outside the timed collection interval. The additional prelaunch cost has not been measured.

Retain the original accuracy protocol. Stop at the first invalid control or refusal. Finish all 21 fixed observations before the 21 natural completions. They cover seven inputs in three conditions across two phases. Require matching predictions and active state where equivalent, all 32 transfer fields, six correct complete transfer answers, no lost answers and no privacy failures. Preserve the two previously incorrect controls and the separate opening-digit failure. This work changes neither scoring nor release behavior.
