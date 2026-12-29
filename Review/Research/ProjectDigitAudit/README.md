# Distinguish the first digit split from the stop

This offline check covers **one previously scored 32,704-ID question**, the original logbook. All indices are zero-based. The 64 predictions include forced work beyond the first stop. Only the visible answer counts.

| Public observation | Index 43 | Field seven | Index 48 | Field eight | First stop | Exact |
|---|---|---|---|---|---:|---|
| K32/V64 | 8 | Birch | stop | absent | 48 | no, 7/8 |
| K32/V32 | 4 | Cedar again | space | Elm | 55 | no, 7/8 |
| Separate full BF16 reference | 8 | Birch | space | Elm | 55 | yes, 8/8 |
| K32/V64 with schema assistance | 8 | Birch | supplied space | Elm | 55 | yes, assisted only |

K32/V64 and K32/V32 share the first 43 free IDs. Before index 48 they differ at 43–46. The last consumed ID at 47 agrees, but these are different histories. The [earlier K32/V64 observer](../../docs/prefill/project-cycle2/evidence/choice-01/verified.json) put stop above its unique runner-up, space, by **3.375 raw logit units, 18 BF16 steps**. The K32/V32 margin at 48 and its free decision after a fully correct Birch are unobserved.

The [full BF16 reference](../../docs/prefill/project-cycle/evidence/precision/verified.json) shares all 48 correct IDs with K32/V64 and freely continues. It agrees with the [assisted K32 answer](../../docs/prefill/project-cycle2/evidence/schema-01/verified.json) through stop 55 and differs at forced indices 60–63. That agreement shows a successful continuation was observed. It provides no cross-profile state equivalence, performance credit or proof of a value-width effect. The original free scores stand.

## Run from the review root

~~~sh
D=Research/ProjectDigitAudit
python3 -I -B -S "$D/review.py"
python3 -I -B -S "$D/test_review.py" -v
~~~

The default returns the historical comparison and leaves margin_43 null. It uses the pinned [DigitChoice](../ProjectDigitChoice/README.md) and [OrderAttribution](../ProjectOrderAttribution/README.md) readers, their public dependencies and the precision archive. Tests replay synthetic rank and state observations in memory, with no model, device or files written.

For a subsequent sealed observation, supply the independently recorded plan and evidence SHA-256 values. Pass only the full report from a fresh *primary* DigitChoice replay of that exact seal. Its checks of process sampling and reinflated prompt and output bytes remain required. Save the report outside the seal and this source directory.

~~~sh
"$PY" -I -B Research/ProjectDigitChoice/study.py replay "$DATA" --tokenizer "$TOKENIZER" \
    --pin "$PIN" --evidence "$EVIDENCE" > "$REPORT"
python3 -I -B -S "$D/review.py" --digit "$DATA" "$PIN" "$EVIDENCE" "$REPORT"
~~~

The equivalent runpy entry points are published() and audit(data_path, pin, evidence, verified_report_dict). A terminal primary failure retains its nonzero status. The audit can still describe that report, with no margin. A partial group also withholds the comparison. Only digit_status equal to observed permits interpretation.

The audit reconstructs the plan, file manifest and attempt chain, checks the fired modes, compares all 64 IDs and rescored slots, and requires observer-off/on equality of 240 logical planes at both 32,704 and 32,767 rows plus the prefix recheck. Only K32/V64 has historical planes to compare. These snapshots cannot prove equality of every transient, or reconstruct discarded logits.

## Read the prospective contrast

* A strict reversal means each profile gave its chosen digit a strictly higher score than the other proposed digit. A tie in K32/V32 can pick ID 19 over 23 by the lower-ID rule. An alleged K32/V64 tie between these two would contradict the observed winner.
* The two-digit gap and the full-vocabulary runner-up gap answer different questions. The latter can be small while the other proposed digit is far behind. Raw values are rounded pre-argmax logits. Steps count adjacent finite BF16 values, merging signed zeros.
* Holding all other scores fixed, the minimum upward change of the alternative is the gap plus one step when its ID is higher than the winner. For example, one step behind ID 19, ID 23 needs two steps to win. Lowering only the winner can fail if a third token precedes the alternative. Null means no such finite change. No logits are modified.
* Proximity reports both, mixed or neither profile within one step. Mixed rejects the two-sided closeness hypothesis in DigitChoice. Neither also meets the stronger [FieldStability](../ProjectFieldStability/README.md) rejection criterion. None of these outcomes establishes what the model would generate after changing a digit.
