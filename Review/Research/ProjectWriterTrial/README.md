# One more tentative A prediction with B pending

[WriterHandoff](../ProjectWriterHandoff/README.md) defines this proof. This folder supervises six independent 8K processes and replays their evidence. The operator must first replay a separately sealed [PairedPilot](../ProjectPairedPilot/README.md) with 10 of 10 verified attempts. A stopped or incomplete predecessor blocks the entire comparison.

Each run makes two ordinary 22-ID controls, prepares two replacements and attempts ordinal 23 for both. A accepts 18. B's 22 remains private and pending while A attempts 24. B accepts its result last. Active-state digests at 22 and 23 must match the authenticated parent in all six runs. The first copy establishes the additional A digest at 24. A missing or altered digest stops the study.

| Index | Ownership | Order | Extra A result | Submitted and drained |
|---|---|---|---|---:|
| 0, 1 | Fresh copy | AB, BA | 24 | 2 each |
| 2, 3 | Move | AB, BA | 24, same state as copy | 2 each |
| 4 | Move | AB | Local veto before commit, A23 retained | 1 |
| 5 | Move | BA | Local cancellation after commit, A23 retained | 2 |

Expected totals are 264 control callbacks, 280 tentative callbacks including 16 extensions, and 11 drained commands. Every process must return 1,200 wrappers and release 720 private planes on copy or 480 on move. Both paths charge the held branch, prepared branch, all writer storage and a future 112.5 MiB chat. KV requirements are 1,170 MiB for copy and 1,057.5 MiB for move under the 2,560 MiB ceiling. Explicit lane scratch adds 34,652,160 bytes. There is no credit or live publication. Only two synthetic prompts are eligible. These local fault controls cannot measure external revocation, sustained service, complete answer quality, throughput or time savings.

## Independent CPU checks

Run from the review root using Python 3.11 or newer. The tests construct synthetic receipts in temporary directories and exercise both the prior raw replay and the current chain. The simulated child checks the real command construction, environment, relative clocks, held sample and receipt path. No native code or checkpoint is needed.

~~~sh
D=Research/ProjectWriterTrial
python3 -I -B -S "$D/test_study.py" -v
~~~

In the full source checkout, add **--full-source** to test in-memory generation from a synthetic predecessor. This optional test also proves that a surrogate reader hash fails exact source regeneration. It never stages files. The public tests have no dependency on the native source tree.

## Inputs and provenance

* Use the approved tokenizer, original project fixtures, 10-file checkpoint, private handoff slot, matching Xcode products and an exclusive AC-powered M5 queue. The queue must supply OS_CORE_QUEUE=1, OS_REQUIRE_POWER=1 and OS_LOCAL_M5_QUEUE=1. The collector sets the child-only host, handoff and ACK flags. No external arguments can change arm, limit, command or prompt.
* Obtain the external parent plan and evidence hashes independently. Follow the [conditional stage procedure](../ProjectWriterHandoff/README.md) with those exact hashes to create and check the binary. Hash the fully authenticated stage as shown below. Freeze that SHA and the binary receipt outside the study. The bundled [dry inventory](stage-dry.json) is a public structural reference. Its SHA, 0d4b0e882969f72a6b8a97bdd010b850f22caf998519d0be865d983fcb11b47a, and its empty-parent reader are always rejected as live inputs.
* At registration and immediately before and after each accepted child, the supervisor regenerates the source using the raw parent proof. It verifies 25 staged files, all seven local objects, the executable and all 20 linked Release objects. It rechecks the authorized public and private fixture boundaries, prompt bytes and model lease. Public replay reconstructs 24 static file identities, the parent proof, Release inventory and complete manifest. The remaining reader digest is bound by the independently supplied stage SHA because that source embeds the four parent states. Public replay can verify attested digests but cannot prove a device produced a receipt. The optional full-source replay regenerates all 25 hashes.

## Coordinator procedure

Only the queue owner should execute this section. Start in the full checkout and use a new private DATA folder, an absent SEALED destination and the stage's original OUT directory. The freshly minted STAGE must come from the rendered manifest with a successful parent. Abort if any source, build or control check fails. The command below prints the expected stage SHA for independent comparison.

~~~bash
set -o pipefail
D=Research/ProjectWriterTrial
H=Research/ProjectWriterHandoff/stage.py
R="$D/study.py"
A=(--paired "$SEALED_PARENT" --pin "$PARENT_PIN" --stamp "$PARENT_STAMP" --tokenizer "$TOKENIZER")
"$PY" -I -B "$H" --root . "${A[@]}" | shasum -a 256
"$PY" -I -B "$H" --root . "${A[@]}" --out "$OUT" --check --xcode "$XCODE"
P=(--paired "$SEALED_PARENT" --parent-pin "$PARENT_PIN" --parent-stamp "$PARENT_STAMP"
   --tokenizer "$TOKENIZER" --stage "$STAGE")
L=(--slot "$OUT" --xcode "$XCODE" --model "$MODEL" --fixtures "$F")
bash "$LOCK" "$PY" -I -B "$R" init "$DATA" "${P[@]}" "${L[@]}"
~~~

Retain the printed plan PIN independently. Each **run** consumes one integer I from 0 through 5 in order. Review each return before advancing. No unattended loop or retry. Wait for the prior command to exit before inspecting or sealing. Capture the seal's STAMP independently.

~~~bash
bash "$LOCK" "$PY" -I -B "$R" run "$DATA" "${P[@]}" "${L[@]}" --pin "$PIN" --index "$I"
"$PY" -I -B "$R" inspect "$DATA" "${P[@]}" --pin "$PIN"
"$PY" -I -B "$R" seal "$DATA" "${P[@]}" --pin "$PIN" --out "$SEALED"
"$PY" -I -B "$R" replay "$SEALED" "${P[@]}" --pin "$PIN" --stamp "$STAMP" --full-source
~~~

A started marker precedes the operational preflight. Wrong pins, an unauthenticated parent, an unsafe directory or a spent index fail before touching an untrusted chain. A failure after the marker consumes that index. An orphan marker is terminal with unknown phase. Allowlisted failure receipts distinguish preflight, launch, capture, attestation and state failures. Child exit 78 records native quarantine. Unknown reasons collapse to their phase. Private stderr and unvalidated events are excluded. Failed attempts supply no performance, command or successful callback totals. Only a complete series or first terminal failure can seal. The CLI exits 1 on a verified stopped series. A corrupt record, extra file or reordered chain rejects replay.

The original ACK protocol holds the reader through a final process sample. The live guard checks AC, swaps and sampled memory. Replay also requires the matching binary and command, zero missed polls, a sample during preparation, intervals at most 1.5 seconds, correct callback order and every measured high-water value strictly below 12 GiB. A sample can miss the entire handoff. The count of pending-window samples conveys coverage only. The held final sample follows disposal of tentative writers.

## Coordinator import

Load study.py with runpy.run_path after checking its source digest. Functions return the same JSON-safe report on a verified closure.

~~~python
close(folder, pin, stamp, paired, parent_pin, parent_stamp, stage_pin, stopped)
replay(folder, pin, stamp, tokenizer, paired, parent_pin, parent_stamp, stage_pin, full_source=False)
~~~

**close** accepts only an explicit boolean disposition and recomputes both raw chains offline. **replay** additionally reconstructs the fixtures using the original tokenizer. Keep the parent directory external to the child's exact inventory. A seal contains plan.json, one NN.started and NN.json per success, then at most one terminal NN.started with an optional NN.failure.json. The stamp hashes the canonical sorted filename-to-SHA map. No separate registry or summary can substitute for replay.
