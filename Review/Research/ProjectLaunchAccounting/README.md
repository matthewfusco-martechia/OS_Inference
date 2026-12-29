# Where does the first process spend extra time?

Four binaries show a larger interval outside the child’s instrumented section on their first recorded use. The archived clocks leave both launch and exit as possible explanations. No change to fresh first-token time follows.

| Sealed cohort and binary | First slot | First residual, ms | Later slots at same length | Later median, ms | Difference, ms |
|---|---:|---:|---:|---:|---:|
| [Tight 8K, m5extended](../../docs/prefill/project-cycle2/evidence/tight-01/index.json) | 0 | 474.910 | 3 | 106.242 | 368.668 |
| Tight 32K, m5attnl | 4 | 440.999 | 3 | 99.240 | 341.759 |
| [Control 8K, G64](../../docs/prefill/project-cycle2/evidence/control8k-01/index.json) | 0 | 436.882 | 9 | 116.055 | 320.827 |
| Control 8K, K32 | 2 | 452.588 | 9 | 88.776 | 363.811 |

**Keep the cohorts separate.** In every row the parent interval starts immediately before process creation and reaches observed termination. Tight uses the [TimedState collector](../ProjectTimedState/study.py#L230). Subtract entry-to-turn plus turn-to-audit-end. Control uses the [8K collector](../ProjectFastK32Check/launch.py#L80). Subtract its [entry-relative return stamp](../ProjectControl8K/stage.py#L145) directly. It already includes the turn and any active-state checks inside it. The remaining time in either case includes pre-entry work, post-stamp serialization, teardown, sampling and waiting for observed exit. Parent seconds are rounded once to nanoseconds. The residual [x,x] is an arithmetic result at recorded resolution. Launch alone could take anywhere in [0,x], with a complementary tail. Supervisor checks outside the process interval stay outside it.

The first process here means first in registered order for that executable SHA-256. Machine, OS, filesystem and compiler cache histories are unknown. Tight starts each length with the dictionary at stock pitch. Control starts each binary on an audit. Even the second audit of each Control binary has a smaller residual (111.165 and 107.637 ms), but the route also changes. Later slots include all controls, treatments, audits and incorrect answers. The comparison is descriptive. These records establish neither a cold launch cost nor potential savings. Forced ID 64 does not date a natural stop.

## Offline replay

Run with Python 3.10+ in the research root. The fixed replay needs only the two publication directories above. [account.py](account.py) checks the pinned indices, report and summary hashes, exact file inventories and plan/receipt chains. It rejoins each process clock and child state to its registered slot and same-binary group. Reported correctness comes from the authenticated parent, with no new scoring or prompt reconstruction.

~~~sh
D=Research/ProjectLaunchAccounting
python3 -I -B -S "$D/account.py"
python3 -I -B -S "$D/test_account.py" -v
python3 -I -B -S "$D/test_account.py" -v --parents
~~~

The optional flag also uses the public synthetic fixture writers and CPU reviewers from both natural panels, with temporary files confined to this folder. No actual process launcher, model or tokenizer is used.

## Natural completion adapter

Only consume a complete 16-slot [NaturalState](../ProjectNaturalState/README.md) or [K32Completion](../ProjectK32Completion/README.md) review that has already passed its own independent replay. Supply the **externally retained** SHA-256 of the publication index. For a prepublication export use the sealed records directory, verified report bytes (or the canonical dictionary), plan pin, evidence seal and externally trusted SHA-256 of the verified report with its LF.

~~~sh
python3 -I -B -S "$D/account.py" --natural "$PUBLICATION" "$INDEX_SHA256"
~~~

~~~python
from runpy import run_path
account = run_path("Research/ProjectLaunchAccounting/account.py")
result = account["natural"](records, verified, pin, evidence, report_sha256)
~~~

The adapter refuses incomplete, changed or stopped panels and does not summarize a surviving subset. Retain their original failures. For complete panels it checks the registered observer revision, guard exits, immutable outer chain, event order, wire digest, child clock receipt and matched parent summary. Wrong or capped answers stay visible with no correct-stop credit. The parent alone verifies the tokenizer, scorer, sampling and engine semantics. Supplying self-chosen hashes provides no independent authority.

### Causal bounds

Let d be the unknown time from parent launch to child entry. Use elapsed intervals only, assuming both same-device monotonic clocks advance at equal rates over the run. Let R, G, Hᵢ, D and X be the parent's ready, GO-send, each ID receipt, wire-drain receipt and first observed exit. Let r and t be child ready and turn relative to child entry. Let cᵢ, u and a be child callbacks, generation return and audit end relative to turn. The [parent wire](../ProjectBackendClocks/wire.py#L80) records G before sending. Both [G64](../ProjectNaturalState/Natural.swift.in) and [K32](../ProjectK32Completion/Completion.swift.in) start the turn after reading GO. Each child event precedes receipt at the parent.

~~~text
max(0, G − t) ≤ d ≤ min(R − r, minᵢ(Hᵢ − t − cᵢ), D − t − u, X − t − a)
audit end to observed exit = X − t − a − d
observer tail = elapsed − X
~~~

An empty interval is rejected. The first two components trade off exactly. Never add their separate maxima. The observer tail is measured separately. First-minus-later intervals subtract the opposite median endpoints. A common reference binary seen first at 8K does not become new at 32K. K32 uses one binary for both arms. The wire can remain buffered after child exit, so no ordering between X and D is presumed. The exit observation includes scheduling and polling lag. No recorded boundary isolates kernel compilation, dynamic linking, actual OS exit or display to a user. These results grant no dispatch, ranking, release or benchmark credit.
