# The 32K Elm error repeated across runs

All **1,536 prediction IDs** from the first 24 processes of the [interrupted diagnostic](../../Review/Research/ProjectPanelStop/README.md) match their counterparts in the [completed diagnostic](../../Review/docs/prefill/project-cycle2/evidence/diag-k32-02/verified.json). This includes both readers on all four edits of document 1. The early Elm miss in [ElmDiagnostic](../ElmDiagnostic/README.md) repeated on that document.

## What the digits show

The test asks whether K32 reproduced the same opening error and returned to the requested digits on the next prediction. To pass, the two archives must agree on every shared 64-ID stream, the completed answers must reproduce the original exact scores, and the early Elm answer must have the same six digit classifications in both runs. Each reader supplied six digits followed by stop 151645 at this position.

| Reader at Elm offset 14,050 in document 1 | Opening digit | Remaining five | Exact credit |
| --- | --- | --- | --- |
| G64 | Maple | Maple | 0 |
| K32 | Maple | Elm | 0 |

The published G64 annotation identifies its full answer as Maple. The scorer uses that observed answer as the rival and the published target as Elm. Those two codes differ at all six positions. In the replay output, T means target only, R means rival only, B means both, and a dash means neither. The shared wrong digit alone cannot identify a retrieved station. K32 answered correctly for Elm at 18,138 and Ash at both positions.

Only the completed 16 pairs count, across four documents with four dependent edits each. G64 scored 12/16 and K32 scored 15/16, retaining all 12 successes and recovering three. The interrupted run contributes zero additional cases. Process 24 failed the 1.5-second sampling rule twice. Its result and the seven unattempted positions are excluded from comparison. All earlier processes in that run remain excluded from scoring and timing.

## Replay from the repository root

```sh
python3 -I -B -S Research/ElmRepeatability/score.py
python3 -I -B -S Research/ElmRepeatability/test_score.py
```

The scorer authenticates the archived report, registered plan and both complete file inventories before comparing outputs. It checks trial order, profile, command, checkpoint, prompt digest pairing and zero reuse. It verifies all 64 predictions against the completed report digest. Visible answers end at the first ordinary stop, 151643 or 151645. Only the complete digit string can earn credit. Post-stop IDs are used solely to test repeatability. Eighteen tests cover the reference result and failures including reordered equal answers, changed post-stop IDs, a missing exclusion sample and inflated denominators. No tokenizer, model, protected confirmation input or external dependency is needed.

## Decision

Keep the miss open. No model, quality gain, active-state comparison or timing claim follows from this replay. A separately approved observer could test whether K32 changes the relative scores of the target and rival digits at prediction 1 while both readers have the same wrong prediction 0 in their answer history. Compare the two digit scores and the actual greedy winner at each step, since other tokens can also win. Use only the four known document-1 edits. Keep the original unassisted metric through the first stop and preserve the three prior passes. No early Elm logit margins were available in these records.
