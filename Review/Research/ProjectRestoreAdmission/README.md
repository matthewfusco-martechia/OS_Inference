# Admission after restoring a shared prefix

**The 32K midpoint edit fits two private agents and a maximum chat under the ordinary 2,560 MiB KV allowance only with the smaller mapping.** Replacing a background slot while retaining both committed agents still exceeds that allowance. These are results of the native byte planner on synthetic inputs. They establish neither a total process bound nor a successful device run.

## Reproduce from the review root

Use Python 3, a C++17 compiler named `c++`, and the pinned engine sources. The temporary binary and generated header live inside this directory and are removed after the test.

~~~sh
D=Research/ProjectRestoreAdmission
python3 -I -B -S "$D/check.py" | cmp - "$D/results.json"
~~~

For a split source distribution add `--engine PATH/TO/Sources/OscillaEngine`. To check the exact local v9 and warmed readers too, use

~~~sh
python3 -I -B -S "$D/check.py" --readers ../project-admission ../project-warm-interactive
~~~

The default run verifies the engine hashes from [ProjectRestoreBudget](../ProjectRestoreBudget/budget.py), links the unchanged `ProjectBudget.cpp`, and checks the midpoint outputs against the independent Python arithmetic. It extracts the original `match`, `complete`, `authorized` and `osc_project_admit_chat` function bodies into inert C++ structs with just the fields those functions read. The extra option pins the two Swift readers and live inbox, compares both budgets and checks equality of the extracted C++ methods. No Swift, MLX, archive, model, GPU or background process is used. Full engine validation, grant issuance and device state remain outside this unit.

## What the thresholds mean

All values below are MiB. The JSON uses bytes. Each pair in the table is stock then fitted. Both synthetic prompts have the same public revision and differ in the first private ID. Each agent requests 64 outputs. Chat has 2,048 private IDs and a 256-output limit. The KV row costs 46,080 bytes. The mapping uses 16 KiB pages, tails round to 512 rows and the maximum chat takes 2,560 allocated rows, or 112.5 MiB.

| Prompt | Verified rows | A plus maximum chat | B with retained A, chat and new reserve | Replace A with both agents held |
|---|---:|---:|---:|---:|
| 8,192 unchanged | 6,144 | 495 / 495 | 720 / 720 | 832.5 / 832.5 |
| 8,192 midpoint | 4,096 | 585 / 495 | 900 / 810 | 1,102.5 / 1,012.5 |
| 32,704 unchanged | 30,660 | 1,575 / 1,575 | 1,800 / 1,800 | 1,912.5 / 1,912.5 |
| 32,704 midpoint | 16,352 | 2,205 / 1,575 | 3,060 / 2,430 | 3,802.5 / 3,172.5 |

The stock 32K midpoint B must defer at 2,560 MiB. Its post-B cases run only as a separate arithmetic control using the v9 experimental 6 GiB ceiling. No deferred operation earns a free release or a new admission. At the fitted midpoint B can lose one more complete chunk and still fit. Seven hits (14,308 rows) suffice, six need 2,610 MiB, zero need 3,127.5 MiB. These variations hold A and the mapping fixed.

* Restore charges the candidate once. After sealing, A charges the held mapping once plus its independent tail and one future foreground reserve. The paused amount passed to chat is only A's unpublished `extra_bytes`. Both reviewed readers use `OSC_KV_CHAT` even for a direct short private slot-2 request. The stricter direct `RUN` example in ProjectRestoreBudget does not apply to these revisions.
* During B, replacing the old chat keeps its entire allocation until commit. The incoming chat uses the renewed reserve, so that simultaneous charge equals B's admission. After fitted 32K midpoint B commits, 2,317.5 MiB remains held. Replacing A adds a new 742.5 MiB tail and a 112.5 MiB reserve on top. Dropping old A before admission would hide the refusal.
* Mapping pitch cannot prove token identity. At the stock 32K midpoint, claiming all 30,660 public rows against a mapping of 30,720 rows gives exactly the fitted B charge of 2,430 MiB. Only 16,352 rows are sealed. The matcher rejects the false count, as must the generation check in `ProjectPrefix.cpp`. The JSON records this invalid counterexample separately. It never becomes an allowed route.

The unit exercises one byte below, at and above required capacity, missing and partial hits, invalid alignment, absent mapping, overflow, wrong scope, width, cancellation, unprepared or decoding state, malformed chat sizes and repeated boundaries. It links [AdmissionMetrics](../ProjectAdmissionMetrics/AdmissionMetrics.cpp) and [Policy](../ProjectAdaptiveDispatch/Policy.cpp) to check missing bounds, generation drift, duplicate identities, held-byte drift and total-budget edges using tiny synthetic non-KV charges. Every held or restored route must stay on the existing policy. Actual workspace, model residency, allocator lifetime and total headroom remain unknown. [ProjectMemoryObservations](../ProjectMemoryObservations/README.md) explains the limits of process observations.

## Smallest next native check

Use an isolated serial v9 host with the existing authorized [fit restore](../ProjectRestoreFit/README.md), the ordinary 2,560 MiB ceiling and one reader per arm. The v9 `Research/ProjectSession/Probe.swift` instead sets 6 GiB. Restore into the empty reader, then generate private A and B using the full public cap and distinct suffixes. Offer one real maximum ticket at A's first remaining complete boundary, with another during B only if admitted. Check the real admission inputs, lease, cancellation, predictions and all active slot digests against separate fresh controls. Stock 32K midpoint B must emit nothing and preserve all prior state. Fitted B must admit and a further A replacement must defer without mutation. Monitor physical peaks, swap and scratch separately.

The warmed live host requires additional work. In `a311ca2` the reader's `enter` rejects scope-only restore after binding. Its `connectLive` requires an empty project, while `generateLocked` and `LiveInbox.open` require complete visible reuse on an existing mapping. A live test needs an explicit one-use owner transition from the verified restored state, checked grants for the full current revision and a separate verified reuse length for the polling window. Shortening the authority or bypassing the existing checks would change the test. The CPU driver grants no dispatch or data access.
