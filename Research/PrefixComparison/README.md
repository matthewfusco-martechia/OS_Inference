# Qwen3-14B 4-bit prefix comparison

**Hold.** Run `python3 -I -B -S plan.py` to print the offline plan and
`python3 -I -B -S test_plan.py` for three checks. The planner reads the
published combined screen at 8K and safety study at 32K. It verifies the
index, plan, report, selected events and workload generator by SHA-256.
No fixture materialization, reserved inputs, model loading or launches.

Hypothesis — selecting whole authorized chunks automatically can reduce
visible wait while preserving every fresh prediction and active byte.
Use the public baseline as donor. The first changed ID in edit_before
is at index 4095 or 16351. The foreign scope has the donor's exact
prompt hash and no grant. The table gives expected automatic hits and
the historical natural-stop control status.

| Case | 8,192 rows | Control | 32,704 rows | Control |
|---|---:|---|---:|---|
| Agent B, unchanged public text | 6,144 | Correct | 30,660 | Correct |
| Edit before boundary | 2,048 | Missing | 14,308 | Wrong |
| Foreign scope | 0 | Missing | 0 | Missing |
| Background agent A | 6,144 | Correct | 30,660 | Wrong |

## Sequence for a separate registration

1. Verify the frozen checkpoint and each input hash under the existing
   exclusive queue and guards. Obtain independent zero-reuse references
   for missing cases. Keep wrong controls as failures. A corrected writer
   requires separate fresh references and cannot inherit older KV.
2. For each case run fresh, automatic, automatic, fresh in separate
   processes with equal donor preparation and private suffixes reset.
   Disable lookup in the fresh arm. Confirm executed reuse, scope and
   digest of the actual backing. Record donor creation or restore cost
   separately. Use the original scorer, including foreign-code checks.
3. Pass independently verified normalized observations to `compare`.
   Require every ID through natural stop, active count and cache hash.
   Report first visible and complete-answer nanoseconds from arrival,
   total simultaneous reserved KV including protected chat, startup and
   lifetime process peak in bytes. Require continuous polling, zero swap,
   load clearance, and all existing admission checks in the upstream
   verifier. The numeric floor here covers private active rows and reserve
   only. These checks cannot authenticate raw telemetry or grants.
4. Apply `service` after four-token interruption and complete retry.
   Repeat the 8K compatible long chat at decode eight and 32K unrelated
   short chat at 250 ms in both orders. Compare switches 11 to 10 within
   each group at the original 10% finish threshold. Retain failures at
   indices 24 and 15. Require independently correct background answers
   before 100 matched idle pairs per condition for both chat p95 clocks.

The mutation checks use simulated timing and byte fields with published
answer controls. They reject altered state, predictions, grants, startup,
peak, incorrect cancellation and finish overrun. Five of eight historical
references are absent or wrong. No live collector, performance result,
fresh-read credit or authorization follows from this plan.
