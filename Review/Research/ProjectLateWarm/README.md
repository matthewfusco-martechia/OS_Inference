# Live private chat after private feedback

A conditional 32K K32/V64 correctness check. The WarmKeys executable accepts only its frozen commands, including decode triggers 8 and 16. The underlying sender accepts 1–64. The new stage replaces the entry-point allowlist with two fixed commands. Engine, model settings, admission, preload, scoring and clock code stay unchanged.

## Entry and decision

`prepare` first replays the 14-process shared study, the receiver study, the untimed WarmKeys preflight and the full successful WarmKeys screen. ProjectWarmParity independently locates the first different A/B private digit at delivery 22. Delivery 23 is the first prediction after consuming that digit. The pilot is blocked if both depths already show a real A resume after private feedback. `coverage` preserves each depth's earlier count and names the missing depths. One uncovered depth permits a two-depth comparison.

Each new process preloads and resets the same private chat. It then runs A, B and a separately submitted private ticket. The initial interruptible segment uses depth two in the first process and depth one in the second. Both signal at A delivery 23. A resumed segment always uses the original depth-two ring. The verifier requires the exact per-slot registered inputs, actual natural IDs through stop (28, 28 and 7), all three final active lengths and digests, the original fresh K32 scores, A's zero reuse, B's 30,660 shared rows and zero chat reuse. It checks native request, drain, ticket receipt and service, decoder counters, callback chronology, resumed A delivery and subsequent B. Distinct signal, receipt and drain times can put service later than 23.

`summary.late_feedback_verified` requires two observations, each with an actual native A resume that delivers at least one remaining private digit before stop. An EOS-only resume, a terminal pickup, service in B and the original host's authorized direct dispatch after a definitive deferral are separately visible misses. Retain and seal both valid observations even if one misses. Quality and budget failures, missing samples, swap-outs and interrupted attempts stop collection. Keep the private record and do not restart the attempt. The per-stage issuance and spent markers prevent accidental duplicate launches in that stage, with the sender's exclusive attempt files also enforced. They cannot attest that an operator never rebuilt or copied a stage.

The new executable checks baseline agreement directly on six observed responses and both preloads. This is three repeated questions. It does not retest the old binary's cancellation contract. It cannot establish live cancellation, erasure, a reset between different private prompts, the precise contents of speculative work or a latency benefit. The G64 A miss at 21 IDs remains in the earlier comparison. No G64 claim, p95 qualification or deployment change follows.

## Offline

From the repository root with Python 3.10+ run `python3 -I -B -S Research/ProjectLateWarm/test_study.py -v`. The replay fixture uses published synthetic controls, an artificial receiver prerequisite, synthetic clocks and memory counters. The in-memory patch test skips if the approved source siblings are absent. Stage SHA-256 is `c910d8780438f6cf0529b72bb2bdc6b108a204a53a2fe6dbf597b212f51cbe31` and its file-map hash is `806d0e498b23811959933fd43a80947e1711af55e40497c6445a596d0648cf95`.

Use `study.py`'s `replay(folder,pin,stamp,tokenizer,parent,receiver,control,screen)` with each ancestor given as `(sealed_directory,plan_sha256,registry_sha256)`. It returns `pin,summary,scores,runs`. Replay needs the public dependencies, pinned tokenizer and sealed data only. `summary.complete` reports coverage independently of success. Read `summary.observations`, `missed_depths`, `pending_depths`, `genuine_resumes` and `private_digit_depths` for the distinction.

## Supervised protocol

Use a fresh private `W` under `.build`, the authorized lock, approved sibling trees and the four externally pinned seals. `CONTROL` is the one-process WarmKeys contract and `SCREEN` its matching 16-process screen. Keep all external pins, operator build provenance and the new binary digest. Stage hashes alone cannot prove compilation. Review preflight before scheduling any build.

~~~bash
set -euo pipefail
umask 077
export OS_REQUIRE_POWER=1
D="$PWD/Research/ProjectLateWarm"
SLOT="$W/engine"
T=("$PPY" -I -B "$D/study.py")
H=(--tokenizer "$TOKENIZER" --parent "$PWD/docs/prefill/project-cycle2/evidence/sharedk32-32704-01/data" \
  fa760845b26f0cd2973295c24fe7affea58c45d1d073fe5d5b90bcf7ebfca847 \
  595af0d00b5552ede24b4db76009ccb64a4af13a060f9d3a611d44ab698433e7 \
  --receiver "$RX" "$RX_PIN" "$RX_STAMP" \
  --control "$CONTROL" "$CP" "$CS" --screen "$SCREEN" "$SP" "$SS")
"${T[@]}" preflight "$W/work" "${H[@]}"
~~~

Only after approval, obtain a single exclusive device slot for each physical command. Keep the stage and private work directory in place through completion. Run each index at most once. Verify `PIN` externally before index 0 and `STAMP` before replay.

~~~bash
python3 -I -B -S "$D/stage.py" --out "$SLOT"
bash "$LOCK" bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$D/stage.py" --out "$SLOT" --check
B=(--binary "$SLOT/project-probe" --fixtures "$FIXTURES" --model "$MODEL")
bash "$LOCK" "${T[@]}" init "$W/work" "${H[@]}" "${B[@]}"
bash "$LOCK" "${T[@]}" run "$W/work" --pin "$PIN" --index 0 "${H[@]}" "${B[@]}"
"${T[@]}" partial "$W/work" --pin "$PIN" "${H[@]}"
bash "$LOCK" "${T[@]}" run "$W/work" --pin "$PIN" --index 1 "${H[@]}" "${B[@]}"
"${T[@]}" seal "$W/work" --pin "$PIN" --out "$W/data" "${H[@]}"
"${T[@]}" replay "$W/data" --pin "$PIN" --stamp "$STAMP" "${H[@]}"
~~~

Only the sanitized sealed directory and external hashes are portable. Preserve diagnostic stderr, incomplete work and launch guards privately.
