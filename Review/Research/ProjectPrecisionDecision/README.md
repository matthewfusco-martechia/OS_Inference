# How to read a K32 gain or loss

From the repository root, use Python 3.10 or newer. Both commands are offline and print to standard output.

```sh
python3 -I -B -S Research/ProjectPrecisionDecision/test_review.py -v
python3 -I -B -S Research/ProjectPrecisionDecision/review.py
```

The script reads a **fixed snapshot** of five public `verified.json` files, K32-02, order-01, panel-01, audit-k32-01 and fast-k32-01. It checks their canonical SHA-256 digests and the pinned [recovery helper](../ProjectRecoveryReview/review.py). It opens no prompt manifests or confirmation files. Only synthetic follow-ups enter the tests. Later studies enter through the API after the owner has checked the catalog and replayed each registration.

```python
import runpy
audit = runpy.run_path("Research/ProjectPrecisionDecision/review.py")["review"]
ledger = audit(bank)  # study name -> (kind, summary, replayed report)
```

Supply the complete previously seen bank before rendering a decision. The function expects the authenticated ProjectOutcomes report schema. The primary replays still establish raw token hashes, actual device receipts, authorized prompts, sampling, cache contents and privacy. This ledger checks cross-study identities, stop-aware credit and coverage. An absent entry means no evidence **in this bank**. Within a terminal entry, pending indices mean the registration spent no attempt there. A started process with no verifiable result stays spent. Only diagnostic panels are accepted. No action runs or authorizes a measurement.

## What the fixed snapshot says

| Comparison | Observed result | Consequence |
|---|---|---|
| Original G64 → K32/V64 at 32K | 28 → 47 out of 48 positional fields, 4 → 7 out of 8 exact answers | Gains on four prompts. The archived logbook still misses Elm. |
| Same comparison at 8K | One correct answer on both. First change at ID index 32 after stop 27. First-ID time +10.71%, forced completion +8.84%. | Both initial clocks block confirmation. |
| Three orders of the same logbook | K32 gets 7, 8, 6 of 8 in original, exchange, sham. In sham, Elm replaces Birch at slot 7 and the last slot is absent. | One document. Original already counted. Changing order cannot repair the recorded score. |
| Independent G64 diagnostic | Ash 8/8 and Elm 4/8, with Elm 2/4 at each location. | Four documents with repeated questions. No K32 contrast from a standalone G64 row. |
| Fast K32 registration 01 | 448/448 checked IDs, 5/7 strict observations, three active pairs, attempt index 7 failed verification. | The wrong logbook reproduced twice. No scored dictionary pair or timing result. |

Five of nine G64/K32 pairs agreed through the ordinary stop. All nine changed at least one of the 64 forced IDs. The 19 long positional gains split into eight project, eight dictionary and three logbook fields. Only seven additional codes appear anywhere in the visible answers. Raw digit-run alignment and anywhere presence remain diagnostic. Neither changes the frozen score. Position is a zero-based source offset where known. Slot is one-based answer order. An ID change or stop index is zero-based. A forced clock includes work after stop and cannot measure natural completion.

## Decision rules

- `screen` and `orders` preserve each order and field. `panel_control` is the independent reference. `panel[name]` keeps the dispatch order, role, position, question index, comparable cells, missing jobs and per-document counts. A0/A1 are Ash at 14050/18138 and E0/E1 are Elm at the same offsets. An unsafe cell earns no comparison. A verified loss of a strict answer, field, raw slot, format, visibility or stop vetoes the setting, **even on the final pair or after a net gain**. The 16 cells do not supply 16 independent documents.
- `decision` retains the [registered rules](../ProjectOutcomes/RETRIEVAL.md). A quality pass alone permits considering the seen diagnostic once. Require an improved, loss-free, complete diagnostic with both clocks intact, a linked reverse repeat, matching fresh active audits and the original latency gates for confirmation. A failure cannot be overwritten by another registration. The fixed snapshot leaves confirmation closed and never qualifies a release.
- `control8k` uses A/B for G64 reference/packed and C/D for K32 reference/packed. Four audits precede four timing blocks. CD must improve both clocks overall, in each order and with each block omitted. AD and BD must avoid losses there. Any follow-up applies only to that 8K experiment. A conflicting independent K32 audit blocks support. The original delay remains in the ledger.
- `fast` keeps every K32 projection registration separate, including an interrupted predecessor. `native_width` compares packed widths on seen inputs. `service` accounts separately for repeated natural and forced completions, cancellations and the exact successful parent of packed service. These observations support route checks only. They add no new documents.
- `ordered_interventions` lists controlled changes to prompt keys, values, the last prompt seam and generated history. Only an intact, scored sham negative can support review of the next mechanism. `excluded` keeps all such studies, supplied histories, stop assistance, altered questions and unrelated profiles outside the precision score. The source of a failure cannot be inferred from its association with order or location.
