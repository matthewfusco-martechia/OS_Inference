# Natural cache integrity for fit-transfer-02

A shorter answer changes the active cache cursor. Can the existing receipt checks
distinguish a fresh cache measurement from reused plane digests under a new root?
This disabled, in-memory check can veto inconsistent evidence. It has no launcher
and grants no accuracy, timing or equivalence credit.

## Reproduce

Run from the repository root with Python 3.11 or later.

```sh
python3 -I -B -S Research/FitTransferIntegrity/test_veto.py -v
```

Twenty synthetic tests passed. The suite extracts the pinned natural, panel,
resource and receipt functions from [FitTransferRetry](../FitTransferRetry).
It supplies synthetic parent, scorer, route and operand dependencies. Five altered
panels passed those existing checks and failed the supplemental veto. The first
copied the original final cache into the fitted result. Others changed a layer-zero
value plane or reused one digest across cursors, prompts or plane positions.
Tests also cover lost final fields, stale bindings, timeouts, failed attempts and
reordered controls. No physical inference or reserved inputs were used.
[The interrupted trial](../FitTransferHold) remains closed.

## Replay contract

Use a disposable [open_chain](../FitTransferRetry/receipts.py) after primary
authentication. Call `prefix(chain, files, binding, receipts, terminals)` after each
natural observation. Use `audit` with the same arguments for all 21. Discard the
replay object after each call. Any exception requires a hold. Preserve the original
failure record and leave the suffix unrun.

1. Supply the 64 sealed forced files as a dictionary of names to exact bytes.
   The checker verifies the plan and the 21 attempt, trace and redacted result
   triples against the evidence digest. The first attempt references the plan.
   Each later attempt references the preceding trace. Preserve native JSON bytes.
2. Supply an independently authenticated binding containing `design`, `plan`,
   `evidence`, `phase` (natural), `source`, `binary` and `outer`. The last three
   identify the natural source map, executable and external build record.
   Supply parsed natural receipts and their separately retained terminal digests
   in order. The primary collector verifies the attempt chain and scores.
3. Natural position i uses forced position i from the [registered schedule](../FitTransferRetry/registration.json).
   Check the job, prompt, mode, predictions, prefill and final roots. Compare all
   64 original and shadow IDs, then the natural prefix through the first EOS.
   Count all fitted answer fields in order. The sham contributes zero new
   questions. The primary gate requires six retained answers and 32 fields.
4. Check all 240 planes at 32,704 prompt rows, 32,767 forced final rows and
   32,704 plus emitted count minus one natural final rows. Each [plane hash](../../Review/Research/ProjectActiveKV/ActiveKV.swift)
   includes prompt, cursor and plane identity. Reject reuse across these domains.
   Match original and shadow states exactly. Fitted states must differ while layer
   zero key codes and all three value planes stay fixed for identical consumed IDs.

Keep the original scorer, privacy, runtime, build and resource checks. A new set
of hashes alone cannot establish the underlying buffer contents. Full equivalence
at a shorter cursor requires independent evidence at that same cursor.
