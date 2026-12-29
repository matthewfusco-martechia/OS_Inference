# Fresh K32 retrieval check

This adapter covers only the five independent 32,704-token service controls. The fifth call is a separate 2,048-input, 256-output private ticket. The four agent calls use 64 forced predictions each. The supervisor supplies the tokenizer context, validates resources, handles failed attempts and authenticates the enclosing plan.

```python
import runpy
q = runpy.run_path("Research/ProjectRestoreKeyQuality/quality.py")
refs = q["controls"](ctx)
# Bind refs["parents"] and the complete service fixture dictionary to the plan.
# Keep refs local. Pass only a contiguous, validated prefix of row dictionaries.
observations = [q["response"](i, pin, row, fixtures, ctx, refs)
                for i, row in enumerate(rows)]
decision = q["review"](rows, pin, fixtures, ctx, refs)
```

Use the existing service `ctx` and `compound(32704, ctx)`. The module loads no tokenizer or checkpoint. It verifies the pinned published inventories of `rc-32704-01`, `sharedk32-32704-01` and `k32-02`, then hashes every referenced evidence file. The G64 parent contributes all five request identities and four original scores. The two unedited K32 controls must match every forced ID and the final active digest. The corresponding published natural controls corroborate the first 28 IDs through stop. An edited control has no prior K32 digest and its `control_matched` is null.

A changed identity, ledger, unauthorized disclosure, stale state or unedited control mismatch raises `ValueError`. Preserve that failure in the supervisor. An ordinary edited miss returns a score and leaves the second edit measurable. `eligible` requires the full five-row prefix and four exact visible stopped answers. The ticket receives no score. Use the supervisor's own completion and safety checks alongside this fresh prerequisite.

The original pre-stop scorer takes isolated six-digit fields. A malformed digit run can shift its positions. `run_position` keeps malformed runs in place and `anywhere` counts each expected code found as a complete digit run. Neither grants credit. Both G64 edits have zero original positional hits. Counting raw runs retains one correct position for edited A and three for edited B. These observations describe two questions on the same edited document.

Fresh admission uses 48,640 bytes per row and reserves 2,560 rows for the private ticket. A later restored 16,352-row midpoint with two private tails, ticket and reserve would require 2,565 MiB under the unchanged ledger, exceeding the 2,560 MiB ceiling by 5 MiB. Fresh eligibility grants no shared-service or timing approval.

```sh
python3 -I -B -S Research/ProjectRestoreKeyQuality/test_quality.py
```

The tests read the public parent records, use a decimal-only decoder and mutate synthetic K32 replies. They provide no measured K32 edited outcomes.
