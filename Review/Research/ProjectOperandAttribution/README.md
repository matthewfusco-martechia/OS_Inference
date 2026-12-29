# Where changing attention operands changed decisions

This is a read-only comparison of two previously scored 32K questions. It joins existing records by exact serialized prompt, K32/V64 profile, loaded objects, checkpoint, predecessor, forced IDs and active planes. The 21 processes in seven triplets represent **two questions**. Repeated controls check consistency.

## Reproduce

From the repository root, use standard Python 3.11 or later.

```sh
A=Research/ProjectOperandAttribution
python3 -I -B -S "$A/review.py"
python3 -I -B -S "$A/test_review.py" -v
```

`review(value=None, query=None)` returns JSON-safe data. Each optional argument accepts the corresponding sealed **data** directory. Its ten files must match the frozen plan and evidence hashes for hsv-01 or q-query-01. Once public, both default to the ordinary evidence tree. Absence is shown as pending. An incomplete or different directory fails validation. Use both supplements for the full findings below.

```sh
python3 -I -B -S "$A/review.py" --value "$VALUE_DATA" --query "$QUERY_DATA"
python3 -I -B -S "$A/test_review.py" --value "$VALUE_DATA" --query "$QUERY_DATA" -v
```

The checker reuses pinned grade, active-plane, route and operand witnesses. It checks the redacted file inventory and predecessor links. It does not reconstruct original unredacted stdout, rerun the primary resource audit, read cache bytes or confer eligibility. Use authenticated primary replay for those publication decisions.

## Earlier-chunk prefill on the dictionary

All original and rounded controls reproduced 64 IDs, including stop 55, and the same 240 prefill and 240 final plane digests. One operand changes on each edge below. Prefix lengths count identical consumed answer IDs before the first different proposal. Only IDs 0 through 62 are consumed.

| Change | Other operand | First different proposal | Changed IDs of 64 | Positions |
|---|---|---:|---:|---:|
| K to BF16 | V rounded | 0 | 10 | 8 → 6 |
| K to BF16 | V BF16 | 0 | 11 | 8 → 6 |
| V to BF16 | K rounded | none | 0 | 8 → 8 |
| V to BF16 | K BF16 | 42 | 11 | 6 → 6 |

The two K changes yielded the wrong first digit **before any answer feedback**. That digit fits Birch or Elm. The next uniquely fits Elm among the eight codes, and the complete opening and space match Elm in both cases. K alone swapped Maple and Elm, keeping all eight codes present. Joint BF16 instead duplicated Elm, moved Maple to the last slot and lost Birch. The V contrast with K at BF16 first changes proposal 42 on an identical 42-ID prefix. Subsequent mistakes can depend on that changed output. K-only sufficed for the opening substitution on this traversal. No specific layer, score margin or cause on another question follows.

V alone changed 9,520,457,348 of 9,795,502,080 visited words over 585 calls, and 234 planes at each snapshot, while retaining all 64 IDs. Visits count repeated reads. Later hidden activations can vary even with identical operand selection.

## Same sham order on four other paths

Every tested intervention preserved all 49 IDs through the wrong stop at 48 and scored 6/8. The first wrong digit at 42 fits Alder or Elm. Index 43 distinguishes Elm. Birch is absent. In the separate choice-01 control the intended digit ranked third, 4.5 raw score units below its competitor. Space ranked second at 48, 9.5 below the stop after the error. **The changed paths have no corresponding logits.**

| Intervention | Changed prefill planes | Changed final planes | First different proposal |
|---|---:|---:|---:|
| Final 64 prompt keys during decode | 0 | 234 | none |
| Final 64 prompt values during decode | 0 | 234 | 63 |
| Six layers of older keys during decode | 0 | 240 | 62 |
| Final prompt query with 63 unrounded preceding rows | 234 | 240 | 62 |

For older keys, 5,827 of 6,144 sampled words differed on the step producing 42. The retained first 32,746 rows differed on 216 planes starting at layer 4 with identical feedback. This prefix was hashed after completion. For the final query, all 40 attention outputs changed with the earlier 32,703 prompt rows intact. These two routes produced **identical 64 IDs** despite differing from each other on 234 prefill and 234 final planes. They both reproduced the original order’s 15 forced post-stop IDs, including the single change at 62. They did not repair the visible answer. Final state also includes feedback after the stop. The last emitted ID 63 never became an input.

## Next falsifier, conditional on primary review

The still-open contrast is **earlier-chunk V-only prefill on sham with rounded K**. Keep the 585 layer-major historical attention calls from the V-only dictionary path. Leave the current chunk, singleton query, normal K32/V64 cache writes, decoder, stop, input and grading unchanged. This changes what later prompt chunks read while their representations form. The final-query and decode-side probes leave that work untouched. The joint earlier-chunk study halted on its dictionary sentinel before reaching sham.

A separate registration could use three fresh sham processes in fixed order, original, rounded, then V-only. Require the exact replayed dictionary retention prerequisite, the same source apart from prompt authorization, both sham controls equal to choice-01 at every ID and plane, and a witnessed earlier V-only change with layer-zero prompt planes preserved. Retain the 2,292.625 MiB KV ledger including workspace and reserve, process limits below 12 GiB, complete sampling, AC and no swap-outs. No timing claim.

Falsify the narrow repair if any of the first 42 IDs drifts or if Birch fails to appear in slot seven with its delimiter. A changed first digit alone does not identify Birch. Require the complete Elm suffix, the ordinary stop at 55 and strict 8/8 with no lost fields for a positive sham result. A corrected Birch followed by an early stop is partial evidence only. Halt on any failure. A later independent safety comparison on the other already scored orders would still be needed. Nothing in this diagnostic authorizes it or any new inputs.
