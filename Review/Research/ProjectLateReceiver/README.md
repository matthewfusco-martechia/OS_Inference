# Cancellation after private feedback

The first four callbacks cannot identify the cancelled agent. The two K32 replies on this synthetic project agree for **21** predictions, including the separator after the third public code. The first distinct private digit arrives at callback 22. Callback 23 is the earliest prediction after that digit has entered the decode dependency chain. Both replies stop at callback 28.

The [attribution calculation](../ProjectSharedAttribution/review.py) must derive that cutoff from K32-02. The collector checks the exact stopped streams first against both successful parent studies, then again against the three new unshared controls. Any changed answer, stop, state, authorization, ordinal, resource check or missing command prevents success.

| Index | Natural task | Evidence required |
|---|---|---|
| 0–2 | A, B, private chat in separate processes | No reuse. Each matches its own parent IDs and active digest. |
| 3 | A donates, B receives | Only A and chat remain committed during B's cancellation. |
| 4 | B donates, A receives | Only B and chat remain committed during A's cancellation. |

The private chat arrives at 250 ms. Each receiver hits all 30,660 authorized rows. Its 23 cancelled IDs must equal its fresh prefix and retry prefix, with the first difference from the donor at zero-based index 21. The timestamps must be ordered before the retry. The retry must commit the full original stopped answer and cache. The final audit checks all slots and the original revocation and removal contract. Each loaded admission requires 1,805 MiB including reserve, with 1,686.25 MiB retained under the 2,560 MiB cap.

Only the five allowed run labels and the host cancellation cutoff change in CombinedContract.swift. The reader, kernels and collector wire stay fixed. The native path submits the previous prediction as input to the next step and waits for that result before delivering the callback. **Feedback evidence is logical.** At delivery 23 the nominal history is 32,704 + 23 − 1 = 32,726 rows. One further speculative step can drain. The cancelled mapping is never exported or hashed. No inference about physical erasure, transient contents, timing, deployment or other documents follows. There is no corresponding late G64 comparison because G64 A stops at 21.

## Offline verification

Run from the research root. Standard library tests use inert arrays, public answer streams, synthetic parent receipts and a mock launcher. Optional --combined adds an in-memory composition check. Optional --tokenizer uses the registered tokenizer to reproduce the full synthetic fixtures.

~~~bash
R=Research/ProjectLateReceiver
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --combined ../project-combined -v
"$PYTHON" -I -B "$R/test_study.py" --tokenizer "$TOKENIZER" -v
~~~

For replay, keep this directory, [SharedAttribution](../ProjectSharedAttribution), the [receiver replay dependencies](../ProjectSharedReceiverCheck/README.md), both sealed parent data directories, tokenizers 0.22.2 and the pinned local tokenizer. The native checkout, executable and weights are unnecessary. Supply the independently stored pins and stamps. A completed replay includes nine completed task audits with 189 predictions and 46 separate cancelled deliveries. A terminal failure is replayable too. Check the status, including failures, before using the results.

~~~bash
offline=(--tokenizer "$TOKENIZER" --shared "$SHARED_DATA" "$SHARED_PIN" "$SHARED_STAMP"
         --receiver "$RECEIVER_DATA" "$RECEIVER_PIN" "$RECEIVER_STAMP")
"$PYTHON" -I -B "$R/study.py" replay "$DATA" "${offline[@]}" --pin "$PIN" --stamp "$STAMP"
~~~

The portable Python API is `replay(data, pin, stamp, tokenizer, shared, receiver)`. Both parent arguments are triples of data directory, plan pin and evidence stamp. The plan and report bind the receiver at `parent.pin` and `parent.stamp`, and its shared-key parent at `parent.shared`. Only complete, contract_verified, receiver_a_verified and feedback_verified together with no failures identify a passed check. A successful prefix alone cannot seal.

## Coordinator-only procedure

Require the complete verified 14-command shared-key and five-command receiver studies. Use a fresh private SLOT under .build, the original combined sources at 17f588fd5390862e688b91859d83eeaf2ef7096e, and the same exclusive AC queue as the first receiver. Both stage checks must print `0eedd1962b197f0e2d68d8ed4438a7aba7f6c1d1c53985ef9ba40bf39e7b07b5`. The queue sets OS_REQUIRE_POWER, OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE to 1. Keep at least 10 GiB free with headroom and use fresh RUN and DATA directories under existing private parents.

~~~bash
set -eu
umask 077
COMBINED=../project-combined
python3 -I -B -S "$R/stage.py" --combined "$COMBINED" --out "$SLOT"
bash "$LOCK" /bin/bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --combined "$COMBINED" --out "$SLOT" --check
live=("${offline[@]}" --native "$COMBINED" --fixtures "$FIXTURES"
      --binary "$SLOT/project-probe" --model "$OSCILLA_MODEL_DIR")
bash "$LOCK" "$PYTHON" -I -B "$R/study.py" init "$RUN" "${live[@]}" > "$RUN.pin"
PIN=$(cat "$RUN.pin")

# Retain the pin externally before use. Set I to the next single index, 0 through 4.
bash "$LOCK" "$PYTHON" -I -B "$R/study.py" step "$RUN" "${live[@]}" \
    --pin "$PIN" --index "$I" > "$RUN.$I.report"

# Inspect after the process exits. A spent index cannot run again.
"$PYTHON" -I -B "$R/study.py" partial "$RUN" "${offline[@]}" --pin "$PIN"
"$PYTHON" -I -B "$R/study.py" seal "$RUN" "${offline[@]}" \
    --pin "$PIN" --out "$DATA" > "$RUN.sealed"
STAMP=$("$PYTHON" -I -B -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["stamp"])' "$RUN.sealed")
~~~

Stop on the first failure. All original power, elapsed, ACK, zero-swap, sampling, gap and sampled residency gates apply. Empty or replayed traces, missed samples, gaps above 1.5 s or peaks reaching 12 GiB disqualify the study. Archive only the sealed files and retain the stamp independently.
