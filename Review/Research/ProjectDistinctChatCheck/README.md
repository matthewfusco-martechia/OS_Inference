# Distinct private history at 8K

This six-process synthetic check targets stale private history after background release. A stale prefix of the earlier same-prompt control could reproduce its replacement. Here the two prompts start with the same three template IDs, differ at all six payload positions 3–8 and end in the same 119 IDs. They have identical lengths and allocation needs. The two artificial tickets in [fixtures.json](fixtures.json) are 128204 and 973695. The original 22-input fixture directory stays unchanged.

[contract.py](contract.py) reconstructs both prompts and checks the token IDs and exact visible digits using the original tokenizer. Both private turns must return six correct digits followed by 151643 or 151645 within a 64-ID allowance. They each have 134 active rows, since the stop itself has no KV row. Each clean response establishes its own exact stop and cache digest for subsequent comparisons. Equal digests, changed stops, extra output or any incorrect digit fail the study.

| Index | Profile | Required result | IDs checked |
| --- | --- | --- | ---: |
| 0 | fresh-t0 | Only T0 on an empty reader | 7 |
| 1 | fresh-t1 | Only T1 on an empty reader with a distinct digest | 7 |
| 2 | layer | Replace T0 with T1 at the first synchronized layer, finish A and B | 126 |
| 3 | decode | Replace T0 with T1 after A drains eight IDs, finish A and B | 126 |
| 4 | cancel-chat | Cancel T1 after four correct digits, retain T0, finish A and B | 123 |
| 5 | cancel-agent | Commit T1, cancel A after eight IDs, keep agent slots empty | 78 |

Each loaded process first serves A, B and T0, then releases the agent pair. Each new agent response must match the [registered agent controls](../../docs/prefill/project-cycle/evidence/stop-8192/registry.json). Checks cover both committed and cancelled streams, owner and batch denials, private prompt identity, callback times and all three slots or absences at five snapshots. The nested ticket runs inside A. Its finish precedes A’s finish in the process-wide MLX peak sequence. The old private allocation, replacement and paused parent cost 22.5 + 22.5 + 382.5 = 427.5 MiB during interruption. Admission including the reserve reaches 630 MiB when both agents finish and 607.5 MiB when A is cancelled. Process peaks are sampled separately.

## CPU replay

Run from the repository root with the pinned local tokenizer and a Python environment containing the tokenizers package. The unit tests construct synthetic clocks and counterexamples, including a failed fresh response. They never start a probe. For real replay supply the successful background receipt and the four same-prompt retained receipts in the order below. Each triple comprises the raw study directory, external plan SHA-256 and external verified stamp. The checker reconstructs all five reports and runs the additional timing checks from [ProjectReleaseReview](../ProjectReleaseReview/review.py).

~~~bash
R=Research/ProjectDistinctChatCheck
"$PYTHON" -I -B "$R/test_study.py" --tokenizer "$TOKENIZER" -v

base=(--tokenizer "$TOKENIZER" --control "$BG" "$BG_PIN" "$BG_STAMP"
      --prior "$LAYER" "$LAYER_PIN" "$LAYER_STAMP"
      --prior "$DECODE" "$DECODE_PIN" "$DECODE_STAMP"
      --prior "$CANCEL_CHAT" "$CANCEL_CHAT_PIN" "$CANCEL_CHAT_STAMP"
      --prior "$CANCEL_AGENT" "$CANCEL_AGENT_PIN" "$CANCEL_AGENT_STAMP")

"$PYTHON" -I -B "$R/study.py" replay "$DATA" --pin "$PIN" --stamp "$STAMP" "${base[@]}"
~~~

For portable replay include this folder, the [retained verifier](../ProjectRetainedCheck) and its existing frozen source and fixture dependencies, ProjectReleaseReview, the five parent evidence directories and the sealed DATA directory. Replay uses neither the device executable nor checkpoint weights. A Python caller can load study.py with runpy.run_path and call the following API with pathlib.Path objects.

~~~python
mod = runpy.run_path(str(path_to_study))
ctx = mod["S"]["context"](mod["ROOT"], tokenizer_path)
prior = mod["parents"](ctx, control_triple, list_of_prior_triples)
result = mod["Study"](ctx, prior).replay(data_path, pin, stamp)
~~~

The external stamp authenticates the sealed inventory. Only a complete result with contract_verified true passes. A replayable failure remains a failure even if the replay command itself exits successfully.

## Supervised registration and capture

Use the [isolated stager](../ProjectDistinctChat/README.md) with its registered stage digest 686140e46a7ef37cada2e0fcff9e18d6ff7906c880733abd1a20150ea343c422. Supply an absolute path to the compiled project-probe in its dedicated slot. Run init and each capture inside the approved exclusive queue on AC with OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER all set to 1. The collector rechecks the stage, executable, original 22 input files plus manifest and checkpoint identity. Save PIN externally before the first launch.

~~~bash
set -eu
device=(--native "$COMBINED" --model "$OSCILLA_MODEL_DIR"
        --fixtures "$FIXTURES" --binary "$SLOT/project-probe")
"$PYTHON" -I -B "$R/study.py" init "$RUN" "${base[@]}" "${device[@]}" > "$RUN.pin"
PIN=$(cat "$RUN.pin")

# Make one supervised call per index 0 through 5. Stop after any error.
"$PYTHON" -I -B "$R/study.py" capture "$RUN" --index "$I" --pin "$PIN" \
    "${base[@]}" "${device[@]}" > "$RUN.$I.result"

# After completion or a terminal failure, export to a new directory outside RUN.
"$PYTHON" -I -B "$R/study.py" seal "$RUN" --out "$DATA" --pin "$PIN" \
    "${base[@]}" > "$RUN.sealed"
STAMP=$("$PYTHON" -I -B -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["stamp"])' "$RUN.sealed")
"$PYTHON" -I -B "$R/study.py" replay "$DATA" --pin "$PIN" --stamp "$STAMP" "${base[@]}"
~~~

Each NN.started links the pin, profile, index and previous record digest. The first link points to the plan. Each NN.json carries stage, cases, started_ns, ended_ns, elapsed_ns, ack_ns, swap counters, trace and one event. Start and end use wall time. Event and acknowledgement clocks are monotonic offsets from spawn. The trace contains raw samples, misses and process peak. The host must stay on AC with zero swap-outs, no missed polls, gaps at most 1.5 seconds up to acknowledgement, and every sampled estimate strictly below 12 GiB. These readings cannot exclude shorter peaks between polls.

A spent attempt cannot be retried in the same directory. A terminal NN.failure.json contains only the link and a fixed reason. An interrupted start without a receipt also blocks continuation. Either may seal as unsuccessful. A successful partial prefix may be inspected with replay --partial and cannot seal. Never seal while capture is active. A torn, altered or unexpected file invalidates the evidence.

These public fixtures exercise one serialized research host. The native code checks the authorized token history and emits active-state digests. The offline verifier compares those digests, words and slot transitions. It cannot independently inspect device memory, establish erasure of every stale byte, prove the behavior of another host or authorize a production release. The diagnostic clocks include history inspection and permit checks. No latency or throughput qualification is implied.

## Importer checks

Use `"$PYTHON" -I -B Research/ProjectDistinctChatCheck/test_chain.py --tokenizer "$TOKENIZER"`
from the review root. The tests create five synthetic parent receipts and a
six-process child in a temporary directory. They run the catalog verifier
through the normal CLI and reject ambiguous parents, incomplete controls
presented as successful, private logs and extra attempts. All temporary
evidence stays out of the published catalog. No model runs.
