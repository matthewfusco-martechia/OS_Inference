# Trading one missed field for another at 32K

**Keep K32/V64 as the research comparator.** It is the only tested alternative that improved strict answers on the original eight questions while preserving every G64 success across those questions and both additional orders. It still failed the original and sham logbook orders. None of these fixed policies solves all observed questions. Keep the application default and the existing [qualification gates](../ProjectOutcomes/RETRIEVAL.md) intact.

## Same total, different failure

On the [original logbook](../../docs/prefill/project-cycle2/evidence/order-01/verified.json), two 4-bit readers both have 32-channel key groups. Their first **43 emitted IDs agree**. ID 42 begins the seventh code. Birch and Cedar share its first digit, so the next digit carries information the first cannot supply. All indices below start at zero.

| Reader | First difference from K32/V64 | Raw slot 7 | Raw slot 8 | First stop | Frozen positions |
|---|---:|---|---|---:|---:|
| [K32/V64](../../docs/prefill/project-cycle2/evidence/k32-02/verified.json) | Same | Birch | Absent | 48 | 7/8 |
| [K32/V32](../../docs/prefill/project-cycle/evidence/groups-comparison/verified.json) | 43 | Cedar again | Elm | 55 | 7/8 |
| [BF16](../../docs/prefill/project-cycle/evidence/precision/verified.json) | 48 | Birch | Elm | 55 | 8/8 |
| [Unscaled positions, G64](../../docs/prefill/project-cycle2/evidence/range-01/verified.json) | 23 | Birch | Elm | 56 | 3/8 |

K32/V32 changes the second digit of Birch, repeats the code already emitted at slot 2 and then finishes Elm. Its decision to continue at 48 follows a different prefix. Only BF16 among these alternatives reaches 48 with all the original correct IDs intact. The unscaled answer has a seven-digit run at slot 4, so the original extractor shifts the remaining fields. Its seven correct raw slots do not count as seven official positions.

Across all eight original questions both K32/V32 and K32/V64 score **47/48**. Their gains over G64 overlap in 18 of 19 positions. K32/V32 loses strict completion on the project baseline and agent B, despite all four requested codes being present in order. Both replies start with labels and run to the 64-ID cap.

| Fixed profile | Measured core questions | Frozen positions | Strict with stop | Observed veto |
|---|---:|---:|---:|---|
| K64/V64 (G64) | 8 | 28/48 | 4/8 | Original logbook capped |
| K32/V64 | 8 | 47/48 | 7/8 | Original logbook stops early |
| K32/V32 (G32) | 8 | 47/48 | 5/8 | Duplicate Cedar and two strict losses |
| BF16 | 8 | 46/48 | 7/8 | Maple and Elm exchanged in second dictionary |
| K64/V32 | 1 | 4/4 | 0/1 | Extra text on baseline |
| Unscaled G64 | 6 | 35/40 | 5/6 | Pine and Oak lost under frozen scoring |

The **only** question with all four key × value group sizes is the baseline. Both V64 profiles begin with the same digit and stop at 27. Both V32 profiles begin with the same non-digit at ID 0 and fail strict scoring. K64/V32 stops at 29, K32/V32 reaches the cap. No answer history preceded this split. The evidence covers one question across distinct builds and registrations. It cannot establish a causal effect of value precision. It does give a concrete reason to protect the baseline before crediting any proposed last-field improvement.

The smallest set of previously scored questions witnessing at least one strict failure for **each** fully observed profile is the original logbook plus the second dictionary. Including both stopped profiles requires adding the baseline. The checker enumerates subsets and requires an observed failure for each profile. Missing answers supply no evidence either way. These three are useful early rejection checks. Passing them would still leave the other tasks and orders to verify.

## Remaining uncertainty

G64 gets 4/8 in each question order, with Oak and Pine correct in all three. K32/V64 gets 7, 8 and 6, with six consistently correct stations. Neither K32/V32 nor BF16 was measured in exchange or sham. The [choice observer](../../docs/prefill/project-cycle2/evidence/choice-01/verified.json) sampled **42 and 48**, leaving the shared-prefix split at **43** unmeasured. The [early-key triplet](../../docs/prefill/project-cycle2/evidence/early-02/verified.json) reproduced the failed sham stream and stopped. A one-space continuation or a supplied history cannot repair the original score.

If distinguishing the failure would change the next engineering decision, the smallest informative comparison is one same-build observer-off and observer-on pair per K32/V64 and K32/V32 profile on the original logbook, four fresh processes maximum. Require unchanged raw proposals, all 64 archived IDs and same-profile active planes within each pair. Observe greedy scores of the Birch and Cedar second digits at 43, including winner and runner-up. Reject the near-tie explanation if the winning alternative exceeds its competitor by more than one adjacent representable step in both profiles. Retain losses regardless of margin. No logits or supplied alternatives enter generation. That diagnostic cannot show causality, certify quality or authorize a new run.

## Reproduce

~~~sh
python3 -I -B -S Research/ProjectFieldStability/review.py
python3 -I -B -S Research/ProjectFieldStability/test_review.py -v
~~~

Call review() via runpy from the review root. The default reads the fixed published evidence. Optional root points to docs/prefill. The pinned [helper](../ProjectPrecisionCrossover/review.py) supplies the original target order and study identities. The reader joins 68 verified 32K streams to 43 distinct question/profile cells by input hash and all forced IDs. A repeated control must agree even after stop. Six observer streams and three early-key streams are checked separately. They add no new questions.

The four station lists and four related project requests are the core denominator. Two further orders share the original logbook. The historical file label held_out_dictionary refers only to the already scored dictionary. No confirmation plan, prompt file or tokenizer is needed. This narrow parser cross-checks the published digit runs and strict results for known token pieces. It retains the original pre-stop scores and rejects unknown pieces. Independent short-answer prompts, changed instructions, assisted outputs, timings, hardware identity and latent-state equivalence are outside the comparison.
