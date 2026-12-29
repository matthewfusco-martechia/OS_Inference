# K32/V64 warm 32K screen

This isolated pilot asks whether the K32 natural answers survive an independent foreground submission during real two-agent service. It keeps the earlier G64 miss for A in the comparison. It has no release gate, no 100-pair registration and no p95 inference.

## Eligibility and boundaries

* The 14-process K32 binary accepts the combined contract only. It lacks the independent sender, dynamic resume and warm decoder instrumentation. The dedicated overlay takes the pinned warm implementation at a311ca24 and the reviewed K32 transform from the combined parent. Both ordinary generation and dynamic resume check all 240 physical buffers. A fresh private preload uses the prior K32 active digest. The sender, arrival, callback and stop code remains unchanged.
* K/V groups are 32/64 at four bits. Six planes use 64, 8, 8, 64, 4 and 4 bytes per head and row. A row across 40 layers and 8 heads uses 48,640 bytes. The original 2,560 MiB KV ceiling remains in force. The 30,660 authorized rows occupy 30,720 stored rows, with up to 2,560 per agent and 512 for the 160-token private chat. The loaded final state uses 36,352 rows or 1,686.25 MiB. B's largest admitted requirement including the 2,560-row foreground reserve is 1,805 MiB. These quantities describe allocated KV and admission, separate from sampled residency and process watermarks.
* Registration first replays the fixed 14-command K32 receipt, all five forward/reverse receiver commands with external plan and evidence pins, and the published G64 warm screen. It checks device, checkpoint, inputs, profile, geometry, controls and success. An interrupted, pending or failed receiver blocks registration. The screen additionally requires this binary's own sealed preflight. G64, prior K32, receiver and current binaries must differ. The preflight and screen binary must match.
* Preflight has one process with the forward receiver command. A is interrupted by private chat during prefill. B is cancelled after four deliveries. A and chat must remain intact and B absent, followed by full B retry and revocation checks. There are 63 successful IDs plus four cancelled callbacks. This proves one cancellation path on the staged binary. The combined preflight uses a deterministic service boundary and does not prove cancellation of a real external sender. Keep its totals out of the speed comparison.
* The exact G64 schedule has 16 fresh processes, each with the same private preload and zero retained state before the experiment. Four idle processes and twelve loaded ones span 250/1,250 ms deadlines and native ordinal 8/16 signals. Depth two and one alternate in the frozen order. The authenticated project is shared by A then B. Chat has zero reuse. Each task must match its independent K32 reference IDs, active count, digest, valid stop, exact fields and digit-leading first callback. The fixed denominator is 40 successful tasks, 784 IDs and 40 active states, plus 112 preload IDs. The inherited prior_32k_a_miss witness refers only to historical G64.
* The original warm submission and scheduled visible waits, reset, authorization, owner denial, poll order, decoder windows and agent finish clocks all remain chargeable. A missed service window stays visible with screen_pass false. AC power, zero swap-outs, complete samples, retained final sample before ACK, at most 1.5 s between observations and peaks strictly below 12 GiB are mandatory. An interrupted or invalid attempt leaves its private start/diagnostic files. Stop and retain it. Never discard a failed slot and relaunch the same registration.
* The screen can suggest a depth, with the original paired win, mean wait and completion checks. Its observations are descriptive. A passed screen still requires a separate review and separately registered powered trial for a tail claim. A single historical G64 panel and a later K32 panel do not isolate a timing effect of precision.

## Independent offline checks

From the project-cycle2 root, using Python 3.10 or later, the first command uses only public synthetic records and CPU fixtures. It substitutes toy public prefixes and clocks for unit tests and never constructs a valid receiver archive. The second and third read the pinned sibling sources in memory. No native build is needed.

~~~sh
python3 -I -B -S Research/ProjectWarmKeys/test_study.py -v
python3 -I -B -S Research/ProjectWarmKeys/test_stage.py -v
python3 -I -B -S Research/ProjectWarmKeys/stage.py
~~~

Expected stage SHA-256 is 4f40e8779408ffa2787b10d296ef86727c58dae80c91f18bc9316bb09183be27. Its generated file map hashes to 0514e9686f606ebe41c4a3e3868efa1d782cce1557f2d7074963d4b343be1e5c. The generator checks the untouched sibling trees ../project-warm-interactive and ../project-combined. The adapter reconstructs sources for each hardware step and binds the executable SHA independently. Keep the supervised build output and external executable digest as well. Source hashes alone cannot prove binary provenance.

## Supervisor protocol

Use only an authorized, powered exclusive slot after independent receiver approval. The following Bash recipe assumes the established LOCK, PPY with the pinned tokenizer library, XCODE Release tree, original workload FIXTURES, MODEL, TOKENIZER and independently verified RX, RX_PIN and RX_STAMP for the five-command receiver data directory. W must name a fresh private working directory under .build with enough space. The collector rechecks the registered model, fixed fixture files, staged sources and executable before and after each process. Record every printed pin and registry stamp outside that directory.

~~~bash
set -euo pipefail
umask 077
export OS_REQUIRE_POWER=1
K="$PWD/Research/ProjectWarmKeys"
SLOT="$W/engine"
python3 -I -B -S "$K/stage.py" --out "$SLOT"
bash "$LOCK" bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$K/stage.py" --out "$SLOT" --check
T=("$PPY" -I -B "$K/study.py")
H=(--tokenizer "$TOKENIZER" --parent "$PWD/docs/prefill/project-cycle2/evidence/sharedk32-32704-01/data" \
  fa760845b26f0cd2973295c24fe7affea58c45d1d073fe5d5b90bcf7ebfca847 \
  595af0d00b5552ede24b4db76009ccb64a4af13a060f9d3a611d44ab698433e7 \
  --receiver "$RX" "$RX_PIN" "$RX_STAMP")
B=(--binary "$SLOT/project-probe" --fixtures "$FIXTURES" --model "$MODEL")
bash "$LOCK" "${T[@]}" init "$W/control-private" --profile contract "${H[@]}" "${B[@]}"
# Record CP externally before launching.
bash "$LOCK" "${T[@]}" run "$W/control-private" --index 0 --pin "$CP" "${H[@]}" "${B[@]}"
"${T[@]}" seal "$W/control-private" --out "$W/control" --pin "$CP" "${H[@]}"
# Record CS externally. Check the control independently before proceeding.
"${T[@]}" replay "$W/control" --pin "$CP" --stamp "$CS" "${H[@]}"
H+=(--control "$W/control" "$CP" "$CS")
bash "$LOCK" "${T[@]}" init "$W/screen-private" --profile screen "${H[@]}" "${B[@]}"
# Record SP externally.
for i in {0..15}; do
    bash "$LOCK" "${T[@]}" run "$W/screen-private" --index "$i" --pin "$SP" "${H[@]}" "${B[@]}"
done
"${T[@]}" seal "$W/screen-private" --out "$W/screen" --pin "$SP" "${H[@]}"
# Record SS externally.
"${T[@]}" replay "$W/screen" --pin "$SP" --stamp "$SS" "${H[@]}"
~~~

Only the sanitized control and screen directories and the external digests are replay inputs. Keep private stderr, work roots and executable out of the public archive. The importable study.py function replay(folder, pin, stamp, tokenizer, parent, receiver, control=None) accepts (data_directory, plan_sha256, evidence_sha256) for each ancestry link. Omit control only for the untimed contract. Supply it for the screen. Replay needs the public evidence and pinned tokenizer and requires neither a checkout of the native siblings nor a device. ProjectWarmAnswers can independently reconcile the response totals on the sealed screen.
