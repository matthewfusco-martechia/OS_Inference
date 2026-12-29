# Which missing fields can one space repair?

This is a read-only check on one seen 32,704-ID logbook in three question orders. The original list asks for **Hazel, Cedar, Maple, Pine, Oak, Alder, Birch, Elm**. Exchange swaps Cedar and Elm (slots 2 and 8). Sham swaps Cedar and Oak (2 and 5). All eight source records stay fixed. The [registered layout](../ProjectListOrder/README.md) gives the source offsets. Source offsets and prediction indices start at zero. Answer slots start at one.

| Cache | Order | Emitted station codes, named by their source | First stop index | Correct slots | Anywhere | Strict |
|---|---|---|---:|---:|---:|---|
| G64 | Original | Maple Cedar Maple Pine Oak fragment | none | 4 | 4 | no |
| G64 | Exchange | Hazel Cedar Maple Pine Oak fragment | none | 4 | 5 | no |
| G64 | Sham | Maple Oak Cedar Pine Cedar Alder | none | 4 | 5 | no |
| K32/V64 | Original | Hazel Cedar Maple Pine Oak Alder Birch | 48 | 7 | 7 | no |
| K32/V64 | Exchange | Hazel Elm Maple Pine Oak Alder Birch Cedar | 55 | 8 | 8 | yes |
| K32/V64 | Sham | Hazel Oak Maple Pine Cedar Alder Elm | 48 | 6 | 7 | no |

Each denominator is eight requests. Correct slots use the frozen ordered six-digit extraction. Anywhere counts distinct requested records whose full code appeared before the first stop. Strict requires precisely the expected ordered, unlabelled list. All G64 replies used 64 IDs with labels. Each fragment has five digits and no assigned source. No post-stop text receives credit.

## Limits of the intervention

The [conditional continuation](../ProjectSchemaStop/README.md) may replace the first stop with ID 220 only after exactly seven six-digit fields separated by spaces. Eligibility inspects the reply alone. Two of six order/profile cells qualify.

* **K32 original** had seven correct fields. A separate assisted run actually replaced stop 151645 at index 48, emitted the six digits of Elm and stopped at 55. Its eight-field success remains separate from the seven-field original.
* **K32 sham** has the same stop index, but the first wrong digit is already at index 42. Slot 7 asks for Birch (offset 5,243) and gives Elm (14,050). Slot 8 is empty. No assisted run exists for this order. One further eligible probe preserving those first 48 IDs can add at most one correct slot, zero newly correct strict replies and zero new distinct codes if it appends the requested Elm. The continuation itself is unknown.

The K32 exchange is already exact. No G64 reply triggers this intervention. Both profiles change grades on requests outside the exchanged slots, so the registered order comparisons remain inconclusive. This single document cannot isolate an effect of source position, name or decoder arithmetic. A distinct future experiment would need to test decisions before the wrong Birch digit. The bound applies only when the recorded prefix is fixed.

## Reproduction

Run from the checkout root using Python 3.10+ and the published evidence tree.

~~~sh
python3 -I -B -S Research/ProjectOrderAttribution/review.py docs/prefill/project-cycle2/evidence
python3 -I -B -S Research/ProjectOrderAttribution/test_review.py -v
~~~

For an existing report, call `runpy.run_path("Research/ProjectOrderAttribution/review.py")["review"](evidence_dir)`. The JSON result has `by_arm.g64` and `by_arm.k32`. The three entries in each `cases` map keep their original grades. A nested `schema` is present only for an exact prompt and cache match and otherwise null. A second published logbook checks both negative schema controls separately under `schema_only_controls`.

The checker pins each package index, verifies the bytes of all reports, plans and consumed traces, attempts and redacted results, and checks their registered parent links. It reads K32-02 jobs 8, 9, 12 and 13 and all jobs from order-01 and schema-01. It verifies all 64 original and shadow IDs including suffixes after stop, then checks the first changed token and the actual assisted IDs. Each order has its own prompt hash. Only the original question can join to the old controls. The code reconstructs station assignments from published seeds and recognizes this corpus's fixed digit, separator and label IDs. It relies on the existing verified prompt and raw-output receipts for material removed from the export. It performs no generation, tokenizer loading or confirmation evaluation.
