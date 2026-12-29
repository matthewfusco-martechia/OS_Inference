# One synchronized prediction for two private histories

**Offline decision only. Every result has dispatch disabled.** [step.py](step.py) checks two new writers on a previously sealed project. It models one potential depth-one command, its two pending results and at most one foreground interruption. There is no model, kernel, live permit or gain estimate.

## Reproduce

Use Python 3.10+ from the review root. The default checks read only four pinned public summaries, the existing K32 ledger and this directory. The last two commands also check the matching source checkout in place of `.` if it lives separately.

~~~sh
D=Research/ProjectBatchAdmission
python3 -I -B -S "$D/test_step.py" -v
python3 -I -B -S "$D/audit.py"
python3 -I -B -S "$D/test_step.py" --root . -v
python3 -I -B -S "$D/audit.py" --root .
~~~

[Audit](audit.py) reproduces a collision if two agents use adjacent positions of the **current** three-slot feedback ring. [MetalBackend.mm](../../Sources/OscillaEngine/Metal/MetalBackend.mm#L289) reads input slot `s` and sets its successor to `(s+1)%3`. [Argmax.metal.swift](../../Sources/OscillaKernels/Metal/Argmax.metal.swift#L98) writes that next input. If A uses slot 0 and B uses slot 1, A's feedback overwrites B's seed. The ordinary serial reader never asks for that pairing. Distinct commands using a common mutable cache binding also fail the ownership requirement.

Two existing controls answer other questions. [ProjectScheduling](../ProjectScheduling/README.md) models an atomic whole decode. [SustainedChat](../ProjectSustainedChat/README.md) runs A, B, A, B in order. The [reader](../../Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift) publishes the creator's mapping and completed branch together. Initial B cannot use A's provisional prefix. The first practical candidate is **the replacement pair** after both prior turns have completed. A separate host would have to prepare both new private tails without publishing either one.

## Decision and cancellation

`Step(Pair(...))` accepts immutable synthetic handles. [test_step.py](test_step.py) supplies a minimal fixture. A trusted serial owner would have to resolve the real reader, grants, checkpoint, execution identity, prefix equality and exact authorized public boundary. The handles carry no credentials. Owner IDs must name disjoint backing, including every outstanding retirement, even when two views have different addresses.

* At each boundary provide the current snapshot to `visit`. The writers must have identical absolute cursor and profile, separate current grants, attempts, 240-plane tails and three control buffers each. The only shared object is a sealed read-only map. Writer positions are `prompt − matched + emitted − 1`. The most recently delivered prediction is the seed. One successful step writes its row and produces one new pending result. The new prediction has no KV row yet.
* The dry sequence is encode, submit, drain, deliver A, deliver B, close. `cancel(slot, original_lane)` also models independent grant revocation. A cancellation before submission vetoes the pair. An encoded command needs an explicit never-enqueued witness. Survivors retain their original cursor for a separately checked serial continuation. After submission require the matching drain receipt. A cancelled writer can have a newly written private row even with no callback. Discard that **entire tentative history** only after safe drain. Preserve its prior committed branch. A callback already accepted remains counted and must never be repeated.
* `offer` accepts one independently authorized slot-2 ticket. A pre-submit arrival takes priority. A later arrival waits for the exact drain. The actor accounts for served, cancelled and denied outcomes, then returns to the pending delivery point. No second batch or second foreground pickup can occur here. A stale owner, uncertain drain or invalid callback order quarantines the attempt. Any outstanding hardware drain would still be mandatory. A late or second ticket requires a separate queue decision. No unlimited progress or elapsed-time bound follows from this single transition.
* Stop and limit statuses request an independent final audit before publication. A delivered result supplies one unit of progress for the corresponding branch. This decision never replaces slots or returns capacity. The host would still need to serialize actual callback acceptance with cancellation, keep non-reusable command identities across transactions, and prove active digests, final release and rollback. A new Python object is an independent offline scenario.

## Allocation comparison

All entries are **MiB of KV**, including full pitch padding. The default scenario retains both previous histories, with no prior chat or detached allocations. Each of two new writers uses 2,560 rows. An 8K profile has 6,144 public rows, width 2,048. The 32K profiles match 30,660 public rows at width 2,044, on a 30,720-row allocation. G64 uses 46,080 bytes per row. K32/V64 uses 48,640. Count the public map once.

| Profile | Retained | Pair plus protected chat | While serving short chat | Hold short chat plus fresh reserve | Same with page sensitivity | Dry decision |
|---|---:|---:|---:|---:|---:|---|
| 8,192 G64 | 495 | 832.5 | 742.5 | 855 | 877.5 | CPU candidate |
| 32,704 G64 | 1,575 | 1,912.5 | 1,822.5 | 1,935 | 1,957.5 | Quality hold |
| 8,192 K32/V64 | 522.5 | 878.75 | 783.75 | 902.5 | 925 | No matching profile |
| 32,704 K32/V64 | 1,662.5 | 2,018.75 | 1,923.75 | 2,042.5 | 2,065 | CPU candidate |

The protected 2,560-row chat is 112.5 or 118.75 MiB. During foreground service a 512-row ticket spends that reservation while both candidates remain charged. Before any further step, keep even a cancelled chat charged pending proof of return and protect a new full reservation. An existing older chat stays charged separately. Unsettled owner debits enter every calculation. Two unrelated fresh 32K histories alone with reserve need 2,992.5 / 3,158.75 MiB, above the 2,560 MiB ceiling. Unrelated 8K fits its nominal byte test but fails this pairing rule.

The page sensitivity allows one extra 16 KiB page on every private plane including future chat, as in [RestoreChatPitch](../ProjectRestoreChatPitch/README.md). It is a conservative scenario for the pinned cache lookup. Other donation, alias and scratch behavior remains unproven. The decision additionally budgets six distinct 16 KiB control allocations, **98,304 bytes outside KV**. Each agent has parameter, token and result rings with logical sizes 768, 12 and 12 bytes. Two pending UInt32 results occupy eight bytes inside the result allocations. No release, reuse of the existing global rings or hidden model/scratch headroom is assumed. The device working-set bound is unknown.

## Limit on the next test

[8K sustained](../../docs/prefill/project-cycle2/evidence/sustained-8192-01/verified.json) passed the serial functional screen. Its four windows cannot establish a latency tail. [G64 generation at 32K](../../docs/prefill/project-cycle2/evidence/w-generation-32704-01/verified.json) had 200 correct loaded tasks out of 300, with busy/idle p95 of 287.179 / 235.135 ms from intended arrival. [Shared K32](../../docs/prefill/project-cycle2/evidence/sharedk32-32704-01/verified.json) recovered all 24 scored tasks, retained two deferrals and one cancelled-and-retried control. [Inventory](../../docs/prefill/project-cycle2/evidence/inventory-32704-01/verified.json) leaves total device capacity unproven.

The smallest later falsifier is one replacement step on the existing 8K synthetic project with distinct private seeds. Require both outputs and every active per-head byte to equal independently prepared serial controls in both orders. Challenge a revoked recipient before submit, after drain and between callback acceptances. Retain the earlier chat release obligations, the 12 GiB process gate and the full KV reserve. A shared-ring implementation already fails the CPU check. No live attempt is authorized here.
