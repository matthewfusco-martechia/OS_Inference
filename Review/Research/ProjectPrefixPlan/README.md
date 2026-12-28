# Keep the public project boundary stable

**Screen a separate profile that balances only the private suffix.**
In this length study it keeps all authorized public rows available and
avoids the 6–16 position final chunks created by a fixed stride. It
preserves the original 8,192 and 32,704 chunk lists. It changes 114 of
128 variable-length input schedules, so it needs a new numerical and
quality evaluation.

## Reproduce without a model

Use Python 3.10 or later with the standard library and the existing
`docs/prefill/project-cycle/evidence/length-mix.json`. From this root
with the evidence in the adjacent project-session worktree, run

```sh
D=Research/ProjectPrefixPlan
MIX=../project-session/docs/prefill/project-cycle/evidence/length-mix.json
python3 -I -B -S "$D/test_compare.py" "$MIX"
python3 -I -B -S "$D/compare.py" "$MIX" --verify "$D/reference.json"
```

The evidence SHA-256 is `763029da51d7971e701fbdffd7cd2b78a6c91be1ee2506832f394eeeea858019`.
The reference SHA-256 is `81c975484c0a3ccc8c11c03707040d59266537538a02a983e526ca127c25d18b`.
Omit `--verify` to print the report. The script checks the recorded
digest of 1,090 original matcher and budget rows from pilot `888664c`.
It trusts the original ProjectLengthMix check that the public IDs agree
through the cap. It uses lengths and prepared-data digests only. Rechecking
the original IDs requires the independently registered tokenizer procedure.

## Schedules

Each position belongs to exactly one chunk except the final ID, which
gets its own logits forward. The balanced width for a positive count
`c` is `ceil(c / ceil(c / 2048))`. The three lists in each
`chunk_lists` entry have this order. For example `3x2048+67` means three
chunks of 2,048 positions followed by 67 more positions.

1. **balanced** reproduces the pinned MLX policy on the full prompt
   minus one ID. Only complete chunks entirely within the permission
   boundary may be published. Any unaligned public remainder stays private.
2. **fixed** determines the width once from the authorized public cap.
   This gives exactly 3 × 2,048 or 15 × 2,044 public positions. Keep
   this width into the private region and take its actual final remainder.
3. **balanced_private** uses the identical public list. Where the old
   width already agrees, preserve the entire old partition. Otherwise
   balance the remaining private prefill positions independently with
   the same 2,048 maximum. At 32,711 IDs the fixed profile ends in
   2,044 and 6 private positions. This one ends in 1,025 and 1,025.

The two candidates accept only the two registered public caps. Their
public schedule depends on neither suffix length nor request order.
No padding, trimming or private history sharing enters the calculation.
An implementation must bind owner, profile, cap and checkpoint, compare
actual token IDs, and stop at the first changed or unauthorized chunk.
The offline matcher represents that check by a verified common length
and a grant. Reject cross-profile reuse, even for equal geometry.
Existing callers keep the default balanced profile for **every** length.
Keeping all existing variable-length chunk lists would preclude these
extra matches whenever the first public boundary differs.

## Planning results

Each row covers 240 ordered pairs of distinct questions, drawn from
16 questions per agent. The same questions recur. These counts do not
estimate product frequency. Both candidates have identical admission
and allocation results here. All 240 pairs per layout could reuse the
whole cap, admit B and replace B. The 16 canonical-seed to variable-B
cases per layout also match the whole cap.

| Layout | Existing matches | Existing B admissions | Existing B requirement MiB | Proposed B requirement MiB | Proposed B replacement MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K ticket | 16 | 240 | 540–742.5 | 450 | 472.5 |
| 8K with notes | 20 | 240 | 630–900 | 630 | 742.5 |
| 32K ticket | 74 | 74 | 1,597.5–2,880 | 1,530 | 1,552.5 |
| 32K with notes | 78 | 78 | 1,710–3,060 | 1,710 | 1,822.5 |

The planner includes one retained 41-ID chat, 64 outputs per request,
one maximum 2,560-row chat reserve, 16 KiB pages and 46,080 bytes per
row. It keeps the old B tail during replacement. The first request
holds the prefix plus the larger of a 2,048-row temporary chunk and
the padded tail. For ticket-only prompts the first admission increases
from 450 to 495 MiB near 8K and from 1,507.5 to 1,575 MiB near 32K.
The report separates each admission from the highest requirement across
the three steps. An over-budget row is a counterfactual cost. No denied
request is assumed to have changed live state.

| Pairs admitted under both schedules | Pairs | B private IDs always recomputed | B public IDs recomputed before → after | B forwards before → after |
| --- | ---: | ---: | ---: | ---: |
| 8K ticket | 240 | 12,015 | 1,400,328 → 0 | 1,152 → 480 |
| 8K with notes | 240 | 488,895 | 1,354,356 → 0 | 1,185 → 525 |
| 32K ticket | 74 | 3,292 | 147,414 → 0 | 148 → 148 |
| 32K with notes | 78 | 158,267 | 12,810 → 0 | 162 → 162 |

Forwards include the separate logits step. The private ID totals include
the last prompt ID. The 32K gain is primarily eligibility. Launch count
does not fall on the common 32K subset. Neither count predicts elapsed
time. The KV ledger excludes process memory for weights, MLX temporaries,
cached buffers, token IDs and archive work.

## Arithmetic and next screen

The current chunk keeps BF16 K and V. Earlier history uses group-64
affine4. Shifting a chunk start changes which historical positions have
been rounded. The report counts positions where this start changes.
Even matching starts cannot prove numerical equality after an earlier
hidden-state change. The fixed profile has 12 sub-32-position endings
in this corpus. Balancing private positions removes those endings here.
Very short private inputs remain short by design.

Run an isolated device comparison with one authorized seed, a private
chat, one agent appending 64 IDs and another appending one. Test both
orders. Compare every new-profile turn with an independent fresh run
of the same profile and separately with the original balanced control.
Require exact forced IDs and active KV digests within a profile, preserved
canonical controls, unchanged unrelated slots and a clean cancellation
retry. Report all cross-profile differences and score answers only to the
first stop. Include the shortest ticket and the 6-position overflow cases
in a wider follow-up. Measure resident peaks and swap separately from KV.
The original C++ width checks in the matcher, admission planner and
interactive-boundary validator assume one width for the whole prompt.
Never bypass those checks or accept an old archive under a new profile.
