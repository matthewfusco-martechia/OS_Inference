# Cancellation across the 32K agent handoff

The [supervised probe](../ProjectTransferCancel/stage.py) runs three synthetic processes in order. Agent A stops after 21 IDs, so its ordinal 64 signal fires as a missed trigger. The reader waits up to five seconds to join the detached ticket producer before starting agent B. The sender may complete before the wait starts. This deliberately synchronized experiment makes no latency claim.

| Index | Original receipt | Expected pickup and settlement | Chat IDs | Committed slots |
|---|---|---|---:|---|
| 0 | success | B's first layer serves the ticket | 7 | A, B, chat |
| 1 | cancel-gap | Cancel while queued. B runs all 41 polls. Resolution refused. | 0 | A, B |
| 2 | cancel-four | B's first layer picks up the ticket. Cancel after callback four. Resolution refused. | 4 | A, B |

The checker requires one verified receipt, one submission, no direct retry and an idle inbox. It distinguishes an admitted transfer from a committed publication. In job 2 the original ticket's admission proof must remain, the four IDs must exactly match the natural chat prefix, settlement must precede B's resumption, and all publication fields and the committed handoff proof must be empty. Both cancellations retain 1,651,507,200 bytes when B completes. Success retains 1,675,100,160 bytes.

Replay rechecks the [successful parent](../../docs/prefill/project-cycle2/evidence/t-edge-32704-02/data/) against its complete 12-process registry and the three [fresh G64 controls](../../docs/prefill/project-cycle/evidence/stop-32704/). Parent plan SHA-256 is 3f0b825985f5c41283cc6a4489289756e0e1c5fc8e5043a4ede246a1e696fbae and registry SHA-256 is ed2edbcf3155aef195e466a9af66a411cf627de04cc1efc4af4a3457ac234162. Both agents must match the original natural IDs and active digest every time. **A's original answer still scores zero of four fields.** Matching it establishes fidelity only.

## Offline checks

Run from the research root. Use the pinned offline tokenizer and tokenizers 0.22.2. The tests derive synthetic rows from the published parent, mutate receipt and resource evidence and simulate the launcher. They require neither model weights nor a device. Include this directory and the existing parent replay dependencies in the offline bundle, including ProjectPathCheck, ProjectLiveCheck, ProjectCombinedCheck, ProjectStopCheck, ProjectReadyCheck, frozen project scripts and manifest, and both linked evidence directories.

~~~bash
R=Research/ProjectTransferCancelCheck
"$PYTHON" -I -B "$R/test_study.py" --tokenizer "$TOKENIZER" -v
"$PYTHON" -I -B "$R/study.py" replay "$DATA" --pin "$PIN" --stamp "$STAMP" --tokenizer "$TOKENIZER"
~~~

~~~python
import runpy

check = runpy.run_path("Research/ProjectTransferCancelCheck/study.py")["replay"]
report = check(data, pin, stamp, tokenizer)
passed = report["complete"] and report["contract_verified"] and not report["failures"]
~~~

On a pass there are 147 matched agent IDs, seven committed chat IDs, four cancelled deliveries and seven matched active states. A sealed failure can also replay. Never infer a pass from the replay command's exit status alone.

## Collection under the exclusive device lock

Use the original project-safe-transition revision 3e51caaa6cb02ba5a5416d4cb3b7f8c5c8bd5396, unchanged synthetic fixture directory, registered checkpoint and a new absolute SLOT from the probe. Expected transfer stage SHA-256 is 84f08e55a1175cd6f8c7388e45a81ac8713a774a24f9fbf0313c8fc8d19da492. The operator supplies the exclusive lock with OS_REQUIRE_POWER, OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. The child also receives the handoff, offline and acknowledgement flags. Set RUN and DATA to new paths in existing private directories. Retain PIN separately before the first trial.

~~~bash
set -eu
R=Research/ProjectTransferCancelCheck
live=(--tokenizer "$TOKENIZER" --native ../project-safe-transition --binary "$SLOT/project-probe"
      --fixtures "$FIXTURES" --model "$OSCILLA_MODEL_DIR")
bash "$LOCK" "$PYTHON" -I -B "$R/study.py" init "$RUN" "${live[@]}" > "$RUN.pin"
PIN=$(cat "$RUN.pin")

# Run one supervised index at a time. Set I to 0, then 1, then 2.
bash "$LOCK" "$PYTHON" -I -B "$R/study.py" step "$RUN" "${live[@]}" \
    --pin "$PIN" --index "$I" > "$RUN.$I.report"

# Inspect after exit. Seal only a complete study or terminal failure.
"$PYTHON" -I -B "$R/study.py" partial "$RUN" --pin "$PIN" --tokenizer "$TOKENIZER"
"$PYTHON" -I -B "$R/study.py" seal "$RUN" --pin "$PIN" --tokenizer "$TOKENIZER" \
    --out "$DATA" > "$RUN.sealed"
STAMP=$("$PYTHON" -I -B -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["stamp"])' "$RUN.sealed")
~~~

Before and after each process, the collector verifies the source stage, executable, fixtures and checkpoint. The original sender sampler requires a final live-reader measurement before acknowledgement, complete polls, gaps at most 1.5 seconds, AC power, zero swap-outs and sampled residency strictly below 12 GiB. Polls can miss brief peaks.

Each NN.started consumes the index and links the plan and previous record. Never repeat a spent index. A valid NN.json contains synthetic events and the process trace. An interruption or fixed failure code blocks further launches. Unverified host output, private paths and stderr are excluded. Such failures cannot be diagnosed further from that evidence alone. Replay checks the source-bound host's observations of identity and final logical state. It cannot independently see object pointers, prove physical erasure or qualify release.
