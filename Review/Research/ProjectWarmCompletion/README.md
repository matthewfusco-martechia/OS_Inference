# How long until the completed answer is correct?

A visible first token and a correct completed answer are different events. The [paired warm review](../ProjectWarmReview/README.md) measures the first. This review finds the callback that delivered the **natural stop** to the engine client, after the last answer token. It never estimates this clock from the generation rate. Application rendering and speech are outside these clocks.

## Initial screen

Each entry describes four loaded arrivals during generation, with a separate process per arrival. The question, two agents and document are the same within each length. These are means on previously seen tasks. They cannot establish a percentile or accuracy across projects.

| Input | Predictions in flight | Scheduled chat to correct stop | Correct chat | Correct agents A / B | Correct per service minute | Correct per process minute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [8K](../../docs/prefill/project-cycle2/evidence/w-screen-8192-02/verified.json) | 2 | 591.15 ms | 4/4 | 4/4 · 4/4 | 9.34 | 7.46 |
| 8K | 1 | 456.91 ms | 4/4 | 4/4 · 4/4 | 10.71 | 8.35 |
| [32K](../../docs/prefill/project-cycle2/evidence/w-screen-32704-01/verified.json) | 2 | 574.27 ms | 4/4 | 0/4 · 4/4 | 1.77 | 1.64 |
| 32K | 1 | 528.00 ms | 4/4 | 0/4 · 4/4 | 1.84 | 1.71 |

All 40 replies at 8K and 28/40 at 32K were correct when including idle and reading arrivals. Every 32K agent A reply was wrong. A contributes time but no successes. A correct foreground task cannot qualify an incorrect panel.

## Accounting

* Require the original warm eligibility and replay checks. Consult only the three public synthetic requests in the pinned manifest, digest-checked records and matching direct controls. Preserve the original positional field scores. Compare all IDs, cache digests, prompt digests, stop flags and active lengths. Independently decode the observed digit and space vocabulary and compare the ordered list with the requested list. Reject any unrecognized grammar.
* For chat, measure from the original deadline or token signal and separately from actual submission. Use submission for the idle control. Both agents start waiting when enqueued, including B while A runs. Count at most one success per role and trial. Exact text at the length limit without a natural stop counts as truncated. Show failures in denominators. A role with no correct answer has no correct-answer time.
* Divide strict successes by the sum of full service windows or complete child process intervals. The process clock includes load, private preload, reset, service and exit. Count each window only once, including work spent on failures. Exclude gaps between independent launches and preparation by the external harness. Neither rate measures sustained live traffic. All screens use a fixed 2,560 MiB KV budget and a 12 GiB exclusive process sample limit.
* Accept complete screens or all 100 matched pairs from a replayed warm study. Include successful direct retries from their original enqueue time. A missed target arrival still vetoes the primary first-visible decision. Unserved, interrupted and timed-out attempts require the separate failure ledger. Suppress a p95 unless all 100 requests in that role and condition completed correctly.

## Resource holds

Check `resources_ok` before displaying completion times or rates. A complete replay with any process sample at or above 12 GiB or any missed poll keeps every attempt, outcome and charged duration. The whole comparison then has null per-minute rates and null role means and p95 values, including the unaffected arm. `resource_hold` reports zero-based `over_limit_indices`, `missed_poll_indices`, total `missed_polls` and `sampled_peak_bytes`. Otherwise it is null. This check uses the original replay’s sampled memory definition and includes possible exit polls. A process can miss a brief peak between polls.

Resource status alone grants no latency or release qualification. Check the original eligibility, arrival and first-digit evidence separately. Incomplete records, inconsistent resource receipts, swap-outs and invalid answer or timing evidence still fail validation.

## Replay

Run `python3 -I -B -S Research/ProjectWarmCompletion/test_review.py`. The offline [report](../ProjectOutcomes/report.py) calls `review(plan, report, records)` after digest checks. For full provenance run the [catalog replay](../../scripts/project/second_review.sh) first. No model or accelerator is needed.
