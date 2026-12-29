# Where the list loses a field

One previously scored 32,704-ID logbook, three orders, six unassisted answers. Indices start at zero. These are within-document counterexamples to simple explanations. They do not identify a layer, arithmetic error, prompt effect or cache state.

| Observed decision | Histories before this decision | Different choices |
| --- | --- | --- |
| G64, original vs exchange, ID 4 | Same first request, identical four emitted IDs for “Hazel: ” | 5 vs 4, the first digit of Maple vs Hazel |
| K32, original vs sham, ID 42 | Same set of six correct responses, same remaining Birch then Elm requests, same last nine emitted IDs | 2 vs 7, the first digit of Birch vs Elm |
| K32, original vs exchange, ID 48 | Seven correct responses each, same last 35 emitted IDs | Stop vs space |

G64 changes the first digit before any prior emitted ID differs. Its last 51 IDs then agree through the 64-ID limit. In all three labelled G64 streams, **by ID 23 even eight arbitrary six-digit numbers can no longer fit**. The first 24 IDs leave six numbers to supply. With one ID per digit, the smallest suffix requires 36 digits and five delimiters, or 41 IDs for 40 remaining places. Requiring a terminal stop moves this bound one ID earlier. This optimistic calculation permits dropping every remaining label and ignores correctness. It applies to this observed ID grammar. The strict numbers-only format is already lost at the first label.

K32 has room in each order. It requires no earlier incorrect field to make either error. At ID 42 even a deterministic rule given the output index, completed code set, requests remaining, last 27 prompt IDs and last nine generated IDs could not describe both observed choices. Ten older generated IDs differ. At 48 only the six digits at indices 7–12 differ in the preceding responses. The two questions still differ, including which record is requested last. An identical recent suffix establishes no equivalence of internal history.

## Controlled observations

In schema-01, original K32 again proposed stop at 48. After the supplied space, its preceding 36 emitted or supplied IDs at 49 match the unassisted exchange. The two readers then started different requested final fields correctly and both finished at 55. This checks the observed continuation only. That space changed the history, and no following ID belongs to the original free answer. There is no schema observation for sham.

The source of [ProjectMatchedHistory](../ProjectMatchedHistory/README.md) specifies the original logbook only. Its original K32 choices through 48 overlap this unassisted control. Correctly conditioned choices at 49–55 can check the schema continuation. It never crosses earlier field order with question order, and its G64 teacher switches to the bare format at ID 0. This review opens no matched-history results.

## Optional next question

If identifying dependence on supplied history would change a design decision, use only the already observed K32 prefixes. At 42 cross original and sham questions with each other's first 42 emitted IDs. At 48 cross original and exchange with each other's first 48. In both contrasts the required **next** choice is the same for both questions. Test for the original pair of choices following the question or following the supplied history. Other outcomes are mixed or unresolved. The crossed prefixes deliberately disagree with some earlier requested slots. They are never scored as answers.

A shorter probe would need three own-history controls first (original through both decisions, sham through 42, exchange through 48), then four crosses at most. Require every control proposal through its boundary, consumed-ID receipts, cursor lengths, profile, prompt and resource checks. Stop on drift and never feed back a crossed proposal. This is a design suggestion only. It makes no request for new documents, device time or changes to existing scores.

## Offline replay

~~~sh
python3 -I -B -S Research/ProjectLossIsolation/review.py
python3 -I -B -S Research/ProjectLossIsolation/test_review.py -v
~~~

Call review(bank) with the project-cycle2 evidence directory beside catalog.json. The checker requires completed catalog entries for k32-02, order-01 and schema-01. It reuses the pinned [order receipt validator](../ProjectOrderAttribution/review.py) and measures the contrasts from recorded IDs. Prompt suffix sizes rely on the verified changed-position lists. No prompts are reconstructed.
