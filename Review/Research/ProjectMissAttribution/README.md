# Where the apparent final-field failures start

From the repository root, use Python 3.11+ with the public evidence tree.

```sh
python3 -I -B -S Research/ProjectMissAttribution/review.py
python3 -I -B -S Research/ProjectMissAttribution/spec.py
python3 -I -B -S Research/ProjectMissAttribution/test_review.py
```

The offline reader pins the StrictAttribution and DigitAudit readers and uses their public control inventories. It checks six further evidence indexes, the indexed plan, each result it reads and the report. No model, prompt text, tokenizer, registration or process launcher is needed. The first-stop boundary is the first 151645 or 151643. A position below is a zero-based prediction index. Slot numbers start at one.

## Findings on the fixed controls

Across 98 records there are 12 distinct prompt-file hashes, 22 question and width combinations and 10 strict failures. Repetitions add no new questions. Three G64 logbook answers hit the 64-ID cap while emitting labels. Each also had a wrong numeric identity by index 15. The other seven failures stopped. Their 194 extra forced IDs contain zero digit tokens. Post-stop feedback already consumed a stop, so those tails cannot tell us what would have happened with a space instead.

| Seen K32 order | First problem | Positions | First stop | What the observed suffix establishes |
| --- | --- | --- | --- | --- |
| Original | 48 | 7/8 | 48 | Only Elm is missing. A supplied space at 48 in schema-01 led to Elm and stop 55. This is an assisted result. |
| Sham | 42 | 6/8 | 48 | Elm occupies Birch’s slot. Deleting Birch from the expected sequence gives exactly this answer. The last six IDs and stop equal the requested Elm block one slot early. |
| Exchange | None | 8/8 | 55 | Same document, different question order. |

Only original K32 retained an intact prefix permitting strict completion by changing the stop and regenerating a suffix within 64 IDs. This bound uses the observed bare decimal grammar and checks every prior ID, including unfinished runs. A separate free BF16 route answered original after the same correct 48 IDs with different arithmetic. K32/V32 already differed at 43. Sham's target digit ranked third at 42, and space ranked second at 48 after a wrong prefix. Original's space ranked second at 48 after a correct prefix. These margins cannot identify the responsible internal state. Original and sham agree on 14 of 15 forced tail IDs.

The G64 archive dictionary's malformed opening yields six literal slots but zero credited positions after six-digit filtering. G64 agent A first diverges on a digit at 4, the edited agent cases truncate the first code at 5 and chat breaks format before its stop. These are separate histories. On the already scored second dictionary the joint earlier-chunk BF16 and K-only interventions agree through 41 and both score 6/8. Only the former drops Birch entirely. K-only swaps Maple and Elm. The earlier sham key and value interventions change zero and one IDs respectively, with the sole difference at 63 beyond stop. These negative controls keep their own scores.

## A prospective assisted test

The canonical design SHA-256 over compact sorted JSON with a trailing newline is `886f55be0dbf5d6f9fb43763e0e75af01957314712cabeaf71a66b2ca633d592`. This specification carries no launch authorization. It binds K32/V64 prompt files and full greedy outputs from order-01 jobs 1 and 5 and the active planes of choice-01 controls 2 and 0. Use only fresh isolated processes in this order.

| Job | Question | Feedback rule |
| --- | --- | --- |
| 0 | Original | All greedy, exact archive control |
| 1 | Sham | All greedy, exact archive control |
| 2 | Sham | Borrow original's real inputs at 42 and 43 only |
| 3 | Sham | Borrow original's real inputs from 42 through 47 only |

Birch and Cedar share their first digit, as do Elm and Alder. Two digits uniquely distinguish each in this document. The donor is always job 0's observed output, with each slice pinned independently. No exchange, opposite direction, one-digit variant, full borrowed prefix, supplied separator, stop override, alternate or adaptive job is admissible. Sham retains **its own** first 42 inputs. Job 2 tests whether the remaining four Birch digits come freely. Job 3 tests the free decision at 48 after all of Birch. Stopping there would show the supplied field alone was insufficient. A free space, Elm and stop would show conditional sufficiency in this one history. A space alone would establish only continuation. If histories coincide, the two outcomes must coincide and count as one observation. A stop proposed before 48 censors the endpoint, even if a supplied digit overwrote it. No result here earns task, release, time or unseen credit.

`spec.assess(rows, pin)` checks four normalized observations after separate authentication. Each row needs `index`, `job_sha256` (compact sorted job without LF), `proposals` (64 raw next IDs), `consumed` (63 echoed inputs), `cursors` (32705 through 32767), and `active_kv` in the public K32 plane format. Input j can first change proposal j+1. Thus both interventions must propose the original sham error at 42 and agree through 44. Require the correct prefill and unchanged prompt prefix in all jobs, matching terminal planes for identical consumed histories and changed terminal state for changes within the same prompt. State checks rely on a trusted observer hashing actual active bytes. Receipt consistency cannot prove that by itself.

GeneratedHistory calls one free generation and changes historical operands. CrossHistory selects whole donor prefixes of 42 or 48 and stops at the next proposal. Neither accepts these two feedback windows. A separately reviewed host can reuse MatchedHistory's two-result native callback and cursor check, independently save each proposal, and feed it back outside the two windows. Require signed inputs and source identity, exclusive single-use attempts, unchanged device and memory safeguards, and halt on any control or implementation discrepancy. Keep post-stop material only for comparisons. No observations of the two proposed interventions exist in this analysis.
