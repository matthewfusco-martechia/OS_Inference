# Agent A receiving a live K32/V64 prefix

This correctness check covers five natural-stop processes using the same [dedicated probe](../ProjectSharedReceiver/README.md). It first replays the [14-process shared-key parent](../ProjectSharedKeysCheck/README.md). Registration, each step and replay require its full successful archive and independently retained plan pin and evidence stamp. The parent supplies matching K32/V64 natural IDs and active digests for all three original synthetic requests. The probe must have a new executable hash. The expected stage SHA-256 is 01db7d9cdaa3f29243a66cac0973d48a26e60f163683504e58665ab27892bc38.

| Index | Job | Expected state |
| --- | --- | --- |
| 0–2 | A, B, private chat, each alone | No hit. Each matches its parent control through stop, including the final active cache. |
| 3 | A produces, B receives | Cancellation preserves only slots 0 and 2. |
| 4 | B produces, A receives | Cancellation preserves only slots 1 and 2. |

The loaded processes begin empty. The 160-token private chat interrupts the producer at the first eligible layer after the 250 ms arrival. A always owns slot 0, B slot 1 and chat slot 2. The checker rebuilds the identical authorized 30,660 public IDs in fifteen 2,044-row chunks, verifies distinct private suffixes and requires an exact public hit only on the receiving agent. The reserve is 2,560 rows of 48,640 bytes. The admission peak is 1,805 MiB, with 1,686.25 MiB retained after both agents and chat.

A and B each emit 28 IDs and chat emits seven, including the stop. Loaded replies and active histories must equal their fresh controls. Both cancellation audits require four callback IDs matching the retry prefix, an empty receiver slot and unchanged producer and chat states. Both jobs require final checks on all three slots, foreign-owner denial, three revoked operations rejected and one removal. The 189 completed-turn IDs include 126 in the two loaded jobs. Eight cancelled deliveries are separate.

## CPU replay

Run from the research root with the pinned local tokenizer and tokenizers 0.22.2. Supply the parent's sealed data directory, containing its plan, start links and rows, without catalog sidecars. Keep the [parent replay dependencies](../ProjectSharedKeysCheck/README.md#cpu-reproduction) and its test helper in the offline bundle. Replay needs neither the executable nor the weights. The unit tests fabricate K32 digests and mutate timing shapes from the public smoke archive.

~~~bash
R=Research/ProjectSharedReceiverCheck
"$PYTHON" -I -B "$R/test_study.py" --tokenizer "$TOKENIZER" -v
offline=(--tokenizer "$TOKENIZER" --parent "$PARENT_DATA" "$PARENT_PIN" "$PARENT_STAMP")
"$PYTHON" -I -B "$R/study.py" replay "$DATA" "${offline[@]}" --pin "$PIN" --stamp "$STAMP"
~~~

The Python API is suitable for a catalog that has already authenticated both registrations.

~~~python
import runpy

review = runpy.run_path("Research/ProjectSharedReceiverCheck/study.py")["replay"]
report = review(data, pin, stamp, tokenizer, (parent_data, parent_pin, parent_stamp))
passed = all(report[k] for k in ("complete", "controls_verified", "contract_verified",
                                 "receiver_a_verified")) and not report["failures"]
~~~

## Supervised collection

Set R and offline as above. Follow the probe instructions to stage and build into a new absolute SLOT. The operator supplies the original 22 synthetic inputs, approved checkpoint and exclusive AC queue. The lock must set OS_REQUIRE_POWER, OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE to 1. Use new RUN and DATA directories with existing private parents. Retain the pin outside RUN before launching any step.

~~~bash
set -eu
live=("${offline[@]}" --native "$COMBINED" --fixtures "$FIXTURES"
      --binary "$SLOT/project-probe" --model "$OSCILLA_MODEL_DIR")
bash "$LOCK" "$PYTHON" -I -B "$R/study.py" init "$RUN" "${live[@]}" > "$RUN.pin"
PIN=$(cat "$RUN.pin")

# Set I to the next index, starting at 0. Run once per index through 4.
bash "$LOCK" "$PYTHON" -I -B "$R/study.py" step "$RUN" "${live[@]}" \
    --pin "$PIN" --index "$I" > "$RUN.$I.report"

# Inspect only after the process exits. Seal a complete or terminal study.
"$PYTHON" -I -B "$R/study.py" partial "$RUN" "${offline[@]}" --pin "$PIN"
"$PYTHON" -I -B "$R/study.py" seal "$RUN" "${offline[@]}" \
    --pin "$PIN" --out "$DATA" > "$RUN.sealed"
STAMP=$("$PYTHON" -I -B -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["stamp"])' "$RUN.sealed")
~~~

The collector binds the input files, code, binary, commands, parent and previous receipt. A spent index cannot be repeated. A failed control, missed poll, sample reaching 12 GiB, gap over 1.5 seconds through acknowledgement, swap-out, power failure or interruption stops the sequence. The original process checks also apply. Sample and successful callback sequences copied from the parent are rejected. An incomplete clean prefix cannot seal. A terminal failure can be archived and replayed as a failure.

## Limits

A and B have the same first four predicted IDs. Those IDs alone cannot identify the cancelled agent. Evidence also depends on the source-pinned role assignment, grant, pre- and post-cancel audits, retry, distinct final replies and active digests. It covers logical cache contents and the reported reuse count. It cannot establish physical erasure, exclude unobserved brief memory peaks or establish the hash of every transient mapping. This uses seen synthetic tasks, one loaded process per order and an intentional cancellation. It makes no timing, generalization or release claim.
