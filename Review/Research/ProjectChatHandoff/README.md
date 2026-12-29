# Can a paused agent keep its immutable prefix bindings?

This folder contains a research source overlay and model-free tests. There is no device result for it. The experiment changes the lifetime of 240 read-only Metal buffer wrappers at one already drained boundary. Both arms use no-copy mappings. Neither arm changes the prompt, arithmetic, permissions, native command cursor or 64-prediction natural stop.

## Why measure this part?

[baseline.py](baseline.py) reads only the two published [8K](../../docs/prefill/project-cycle2/evidence/v-screen-8192-02/verified.json) and [32K](../../docs/prefill/project-cycle2/evidence/v-screen-32704-01/verified.json) precommit screens. It checks the fixed registry, plan, report and raw file digests and replays the earlier command clocks. These are host means in milliseconds across **four** recheck interruptions per size.

| Tokens | Receipt to detection | Discard to drain | Drain to chat claim | Claim to visible | Signal to visible | Matched idle to visible | Native resume to next encode |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 0.133 | 1.682 | 0.019 | 175.453 | 177.299 | 175.717 | 1.238 |
| 32,704 | 0.149 | 4.064 | 0.019 | 233.077 | 237.324 | 232.988 | 1.194 |

The prior depth-one check discarded an uncommitted encoding in each case. Its observed loaded queue means were 1.84 and 4.24 ms, compared with 36.64 and 49.65 ms without the recheck. Both earlier screens missed a strict peak-memory gate. The 32K A answer was incorrect. No previous gate is changed here.

The discard-to-drain interval bounds how much time a faster release could remove before the claim on those events. It includes other work. The old records cannot isolate wrapper destruction. Rebinding happens **after** the chat and can affect background progress only. The private chat itself consumed most of the observed wait. Pending committed work still drains. This is a small experiment with a hard upper bound, no claim about a tail, another sender phase or the 100-pair qualification study. Later arrivals can still wait a full prediction.

## Scope and lifetime

[stage.py](stage.py) accepts the source inventory of project-sender-fault 56630cc93be24618996fee4819be20b2f85f1706. That research host includes the corrected terminal sender-failure path. The parent inventory is 217e258329104c4e404da04743b370c4190747b4b9348eb97ccdfdc47eb398a1. The generated tree is 76c652b6d892c0351f0d5b176b12aa58f4295df7897a8d15d2099c458b33136a. A fresh private staging directory is mandatory. The only build variant accepted there is bindings veto. No existing checkout is patched in place.

* OS_PROJECT_BINDINGS=rebuild does the usual finish and begin. OS_PROJECT_BINDINGS=park suspends existing public wrappers before the same finish. Both require the warmed interactive command, depth one while polling and the same precommit hint, fixed sender, grants, ordinary final ACK and canonical inputs. Only decode at 8 or 16 and standalone chat are exposed.
* The C++ segment permits a single suspension after an interrupting, continuing delivery k greater than one. The state must show exactly k−1 submitted and waited commands, at most one in flight and an empty command ring. At k=1 there are no bindings to retain. A real stop, cancellation or late arrival cannot trigger a guessed continuation.
* The capability is a move-only C++ local inside the same dynamic call. It references the original backend, model, bridge, call-local project descriptor, plane table and vector. The mapping must be sealed, scoped to this model and still match all authorized public prompt IDs and positions. On both moves it validates every actual wrapper address and length against the contiguous, aligned, read-only mapping. Resume also checks the private suffix descriptors against their original pointer and length snapshot and requires no overlap. A missing, altered or consumed capability fails closed. Nothing enters the sender, a model field or a public handle.
* The original Swift extended lifetime pins the mapping, tensors and bridge through the synchronous call. The serial reader already excludes concurrent access. The original dynamic and lane guards, sender grant, cancellation and owner checks before and after private service remain in force. Public wrappers leave the active vector. Private agent wrappers are released by ordinary finish. Chat sees an empty backend and its own private input and storage. Rebinding uses the exact delivered ID, position and original suffix and then returns to depth two. No speculative prediction is skipped. An aborted resume destroys the local holder. Failure after attachment goes through the existing finish path.
* The suspended span is 6,144 or 30,720 physical rows × 46,080 bytes, giving 270 or 1,350 MiB. These pages are already charged once in the existing 2,560 MiB KV budget, including the existing 112.5 MiB foreground reserve for background admission. The 32K logical prefix has 30,660 rows. There is no second KV payload. A private descriptor snapshot, the vector and runtime metadata also consume memory. Holding these wrappers across foreground work could increase residency or resource lifetime. A mapped span cannot establish physical residency. No host cap is raised. Measure all existing peaks, and stop on a regression.

The capability assumes the trusted pinned host and the immutable mapping protected by its original owner. It cannot defend against arbitrary host memory corruption. No general-purpose sharing, delayed handle reuse, async GPU access, disk persistence, private-state sharing or cross-user authorization is introduced.

## CPU reproduction

Run from the research checkout. The first two commands use Python standard library and completed records. Source rendering and the C++ test need the pinned sibling checkout. The source test skips when that private checkout is absent.

~~~bash
D=Research/ProjectChatHandoff
python3 -I -B -S "$D/baseline.py"
python3 -I -B -S "$D/test_study.py"
python3 -I -B -S "$D/offline.py" --base ../project-sender-fault
~~~

The C++17 fixture compiles in a temporary child here. It uses the actual staged private dynamic loop, prefix entry, match, lease and backing checks against synthetic descriptors with an inert backend. It exercises both lengths, early stop and limit edges, sender loss, private service, cancellation, stale grants, different owners, changed mappings or suffixes, wrong call, nonempty ring, invalid counts, token reuse and errors around wait, release, callbacks and begin. Python exercises staging drift, the parent sealed records and synthetic markers, timestamps, identity and decision gates. None of these verifies Objective-C++ compilation, ARC timing, Metal lifetimes, actual Swift callbacks or numerical output on device.

## Conditional paired screen

Run 8K first. Advance to 32K only after independent review of the 8K result. Four blocks signal after A IDs 8, 16, 16 and 8. Each block has both arms loaded and both arms alone. Alternate direct versus loaded first, and reverse the arm order after two blocks. Keep all 16 processes, every failed or late delivery, and all A, B and foreground active digests. No replacement samples. Late service cannot qualify.

The extra PROJECT_BINDINGS marker carries the earlier warm and precommit fields plus each decoder's veto.binding object. Its six keys are release_start_ns, release_end_ns, rebind_start_ns, rebind_end_ns, saved_planes and restored_planes. No suspension opportunity gives an empty object. Host timestamps surround real release and rebind in both arms. The additional validation time is charged. A control pair reports 0 and 0 planes, a successful parked pair 240 and 240. The standard collector normalizes clocks at launch.

Require both arms to interrupt within encoding at the designated signal in all four pairs. Require at least three paired wins, covering both signal positions and both arm orders, for release, detection-to-drain, queue, actual first ID, first callback, submission-to-visible and signal-to-visible waits. Across all four pairs require at least 0.5 ms mean reduction at 8K or 1.5 ms at 32K in each of release time, first ID and signal-to-visible. No higher mean rebind time. Mean direct first ID and visible costs may grow at most 1%, and final delivery at most 2%. Require matching original observations, correct visible chats, zero swap-outs and missed polls, sampled residency below 12 GiB, and no peak increase in any of sampled residency, MLX peak or lifetime RSS and footprint for either mode. A timing advance can only justify additional measurement. The previous 32K A miss remains scored as a failure. No p95 or release qualification.

The following is an operator recipe only. Use the standard [combined setup](../ProjectCombinedCheck/README.md), a new absolute staging directory S and new private trial and export paths TRIAL and OUT. The operator owns the exclusive queue, source review and all hardware preflights. No automatic launch or retry is included.

~~~bash
D=Research/ProjectChatHandoff
R="$D/study.py"
N=8192
python3 -I -B -S "$D/stage.py" --base ../project-sender-fault --out "$S"
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
bash "$LOCK" bash "$S/scripts/project/build.sh" "$XCODE" bindings veto
python3 -I -B -S "$D/stage.py" --base ../project-sender-fault --out "$S" --check
P="$S/.build/project/bindings/project-probe"
export PYTHON="$PY" TOKENIZER="$T" OSCILLA_MODEL_DIR="$M"
bash "$LOCK" "$PY" -I -B "$R" init "$TRIAL" --n "$N" --profile screen --native "$S" \
  --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
~~~

Record PIN externally. In one supervised series with unchanged device conditions, use consecutive indices 0 through 15. Each command below is for one process. Stop on a failure, an incomplete receipt or changed power or swap. Preserve any partial attempt. Seal only a complete run, record STAMP externally and replay with the same checker.

~~~bash
bash "$LOCK" "$PY" -I -B "$R" run "$TRIAL" --index "$i" --pin "$PIN" --native "$S" \
  --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
"$PY" -I -B "$R" partial "$TRIAL" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R" seal "$TRIAL" "$OUT" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~
