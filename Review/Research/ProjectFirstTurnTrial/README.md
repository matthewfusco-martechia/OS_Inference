# First-turn pipeline readiness trial

**Operator-only, unrun.** This is a new six-process 16K two-turn experiment. It preserves the [original first-visible miss](../../docs/prefill/project-cycle2/aligned/verified.json), the stopped [turn-window-01](../../docs/prefill/project-cycle2/evidence/turn-window-01/index.json) and the unresolved GPU clocks in [compile-02](../ProjectFollowUpSubmission/README.md). It has no bearing on the 8K or 32K zero-reuse goal. It does not prime the reader before the first prediction.

## CPU and source checks

Run from the project-cycle2 root using Python 3.11 or newer. Omit `--source` for a portable review without the sibling checkout.

~~~sh
D=Research/ProjectFirstTurnTrial
python3 -I -B -S "$D/test_trial.py" --source -v
python3 -I -B -S "$D/pilot.py" dry --source
~~~

Dry assembles the original [FirstTurnReady](../ProjectFirstTurnReady/README.md) map in memory. Its source pin is `2a0d0c8de3933e4b10935cc4d5363859e5ded5efb55fc68a985f03a7794d8542`. Dry stdout hashes to `6d33245f549d324c9f7bbb8f13e4909bac5c5bda5f94542ac8f480241f1ce997` with source and `674d9969153b6fed24058df35b9fcd6043623b8d212f2b2e54e17fa42e4b03e3` without. Neither command needs a model, prompt file, compiler, device or lock. The synthetic test creates its own private files under this directory and removes only its temporary directory.

| Registered code | SHA-256 |
|---|---|
| [pilot.py](pilot.py) | `0acb44e30070c45133454eeb0884c838688bc754a812f7ede2fcd5b59e20e819` |
| [reader.py](reader.py) | `b425541f0a55241d0785b3addfac0874e45f3fa847ba85ef0ba92b77d23f94bf` |
| [review.py](review.py) | `428b09131baf31321d58e889684f073d77e18a0234743fc49d64af55ff1c87ce` |

## Required predecessor

Supply the operator's **independently recorded** plan and evidence SHA-256 values for turn-window-02. Feed the trial export containing plan.json through closed.json. It can be moved. The older reviewer always emits a fixed study label, so neither a folder name nor that label proves which series ran. [review.parent](review.py) rejects the first series' seal and start file, replays the complete [TurnCommitTrial](../ProjectTurnCommitTrial/README.md) under both external pins and checks all 15 processes, both audited controls, the longer continuation, 30 state hashes and 30 natural stops. Its completion must predate this trial. A speed win in the earlier window change is irrelevant. Both arms here use stock window depth two.

~~~sh
F=Research/ProjectFirstTurnTrial/pilot.py
S=first-turn-ready-01
TURN=.build/turn-window-02/trial
PRE=(--turn "$TURN" --turn-pin "$TURN_PIN" --turn-evidence "$TURN_SHA")
"$PY" -I -B -S "$F" check-turn "${PRE[@]}"
~~~

Missing, partial, substituted or unsuccessful parents give no route to registration. Use only an already sealed predecessor. Do not inspect a running slot.

## Coordinator procedure after independent approval

Require the original 48 GiB M5 Pro on macOS 27.2, AC, exclusive direct parent lock, the original a21dc7f public reader at `../project-interactive-check`, its registered Xcode Release inventory, MLX Swift 7ede4fd6 and Swift 6.3-compatible tools. Use the aligned standard model and six original file digests. The 4× YaRN profile has a different identity. The compiler reads the original dependency tree. All modified files, modules, build products and caches belong to the disposable slot. Keep ample free space beyond the 3 GiB minimum.

~~~sh
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
bash "$LOCK" "$PY" -I -B -S "$F" build "$S" "${PRE[@]}"
# Save the printed pin as PIN outside the slot before collection.
bash "$LOCK" "$PY" -I -B -S "$F" collect "$S" "${PRE[@]}" --pin "$PIN" --model "$STANDARD_MODEL"
# Save evidence_sha256 separately as SHA.
"$PY" -I -B -S "$F" replay ".build/$S/trial" "${PRE[@]}" --pin "$PIN" --evidence "$SHA"
~~~

Only `build` creates the unique slot. The private Release package contains the frozen Cmlx target with no external SwiftPM dependencies. Require 195 objects, both edited Metal source attributions and the complete link listing. Replace Cmlx.o and OscillaEngine.o exactly once with those objects and five native objects. The remaining 20 Release objects, headers and bundles are retained. Previous products remain read-only. A compiler or guard failure consumes the build slot. Preserve failure evidence. No substitute build or automatic retry is allowed.

Only `collect` starts model processes. It creates started.json exclusively before any model preflight. Require the same executable, prepared-ID digest, parent registration and aligned model before and after collection. The order is **stock, ready, ready, stock**, followed by **stock and ready direct audits**. No warm-up, interposed request or artificial pause. The parent command, worker cancellation and fallback contract are documented in [FirstTurnReady](../ProjectFirstTurnReady/README.md). A two-second worker expiry is terminal. The compiler cannot be safely killed independently of its child. Preserve all earlier rows. Never rerun a touched session.

Each process must match both original answers, the parent's two active-state digests and the two natural stop IDs before any further launch. Require 16,388 reused rows, 26 added, BF16 pitch 17,664, all 80 active planes, both post-return roots and both direct audit pairs. Require the exact 81 follow-up kernel requests, 80 cached hits on stock, 81 retained pointer matches on ready, no extra MLX submission, 967 counted dispatches in 69 command buffers, including 29 zero-count buffers. Incomplete timestamps are reported without GPU credit.

Each child is bounded by 120 seconds. Collection has a 1,200-second limit. Use all parent guards, up to three idle checks at CPU idle ≥65% and GPU busy ≤15%, no swap-out increase, at least two samples at 750 ms cadence, no misses and a 1.5 s maximum gap. Both resident snapshots, process lifetime footprint, peak RSS and adjusted samples must be strictly below 12 GiB. Poll uncertainty is a stop. No observed peak is an allocation guarantee.

## Evidence and interpretation

Archive only `trial`, its separately recorded pin and seal and the authenticated parent export. Do not distribute binaries, checkout files, raw CLI output or model inputs. The authenticated API is `review.replay(folder, pin, evidence, turn, turn_pin, turn_evidence, partial=False)`. Every link uses sorted compact JSON plus LF and the digest of the preceding record. The seal is the SHA-256 of the same encoding of the map from filename to file SHA-256. Missing, duplicated, noncanonical, changed or extra records fail closed. A digest computed from an unknown directory cannot prove its provenance.

On a supervised failure keep the nonzero exit, external logs and the emitted failure seal. Use `--partial` for a stopped export. An unsealed hard interruption is identifiable only as an incomplete prefix if all surviving files validate and a separate custodian binds that inventory. A failed event can retain a digest of the suppressed row, exit code, elapsed time, peak and sample count. It supplies no accepted observation. No comparison is produced on incomplete evidence.

Read both process orders and each individual clock. Worker cost, the join inside the follow-up clock, parent text/stop/native/API, measured idle, second ID/text/stop/native/API, entry-to-completion, post-return hashing, launch-to-reap, CPU proxy and memory are separate quantities. They overlap. Total process CPU excludes external compiler services. Earlier runs can warm private and system caches. A visible win entirely paid for by startup, first-turn delay, idle or a faster unrelated component fails the [predeclared two-order test](../ProjectFirstTurnReady/review.py). A short control already under 300 ms cannot establish coverage of the original 124.071 ms gap. The strongest possible outcome is a diagnostic signal on one known two-turn fixture. No causal GPU, general tail-rate or release claim follows.
