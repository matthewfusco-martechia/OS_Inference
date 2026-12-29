# Repeat of the unrelated 32K queue

This diagnostic preserves the failed completion check in [c-screen-32704-01](../../docs/prefill/project-cycle2/evidence/c-screen-32704-01/summary.json). Original #15 finished in 139.547 s with priority and #16 in 118.419 s without. The difference was 21.129 s, including 16.012 s in the unrelated request’s successful start-to-first-ID interval. The 1,048.545 s between processes makes the cause uncertain.

Use the unchanged combined executable and its existing public synthetic grants. The four new processes repeat #16, #15, #15, #16, with distinct run labels. Each starts cold at the reader. The two agents have a common request clock. The private 160-ID chat has a scripted arrival exactly 250 ms later. This does not measure an external sender. Mode 10 serves chat after both agents. Mode 11 dispatches chat at the first eligible layer of A. Both request sharing and both must refuse it for the unrelated project.

## Supervised collection

From the research root, set LOCK to the approved exclusive launcher, PY to its Python with tokenizers 0.22.2, M to the original Qwen3-14B-4bit-128K model, F to the existing synthetic fixtures, and D and OUT to new private directories under existing parents. Keep the calls consecutive. The environment flags alone cannot establish exclusivity. Only the coordinator should launch anything.

~~~bash
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
R=Research/ProjectUnrelatedRepeat/study.py
P="$PWD/../project-combined/.build/project/combined/project-probe"
opts=(--model "$M" --tokenizer "$M/tokenizer.json" --fixtures "$F" --binary "$P")
bash "$LOCK" "$PY" -I -B "$R" init "$D" "${opts[@]}" > "$D.pin"
PIN=$(cat "$D.pin")

# Set I to 0, 1, 2, 3 in order. One approved launch per call.
bash "$LOCK" "$PY" -I -B "$R" run "$D" --pin "$PIN" --index "$I" "${opts[@]}" > "$D.$I.report"

# After the process exits, inspect the prefix. Seal a complete or terminal study only.
python3 -I -B -S "$R" partial "$D" --pin "$PIN"
python3 -I -B -S "$R" seal "$D" "$OUT" --pin "$PIN" > "$D.sealed"
STAMP=$(python3 -I -B -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["stamp"])' "$D.sealed")
~~~

The pinned parent, native sources, ten checkpoint files, executable, exact fixtures and device must match. Each start consumes its index. Never run a spent index again. A start without a result represents an interruption once the operator confirms the process has exited. Failures retain the completed prefix and a bounded reason. A performance miss alone does not stop the opposite order.

## CPU replay and interpretation

~~~bash
python3 -I -B -S Research/ProjectUnrelatedRepeat/test_study.py
python3 -I -B -S "$R" replay "$OUT" --pin "$PIN" --stamp "$STAMP"
~~~

The API is `runpy.run_path(R)["replay"](OUT, PIN, STAMP)`. Keep both external hashes. Replay uses the public parent including its data folder, the project-verification manifest, ProjectCorrectThroughput, the original combined and stop/ready checks, and their frozen Python dependencies. It needs no hardware runner, model or tokenizer. Tests mutate the sealed parent in memory and mock the child.

* Every accepted process must reproduce all 56 natural IDs including stops and all three fresh active-state digests. The 21-ID incorrect A reply is preserved. Only the unrelated agent and chat were exactly correct. The original forced controls supply the stop-inclusive prefixes. Four repetitions still cover three distinct questions.
* The unrelated branch must be refused without callbacks or state change. Only the completed A slot is reset. Any already-served chat must survive. Final slots must contain the unrelated branch and chat. This checks exposed state and authorization, without establishing physical erasure.
* Per-task response, text, stop and return offsets use each request’s arrival. U’s queue interval includes the refusal and retirement. The 10% check uses the last emitted ID from A start. Returns, final audit, ACK and process clocks remain separate. Signed differences use 11 minus 10. Disjoint intervals sum to completion time. Their covariances with completion sum to its four-observation sample variance. These contributions can be negative and cannot assign a cause.
* Hold on power change, process swap-out, missed or widely spaced observations, timing or parity drift, or sampled residency or MLX high water reaching 12 GiB. GPU busy must be at most 15% before launch. CPU idle is descriptive. System counters accompany each existing footprint poll. Process compression may occur without system swap-out. Memory windows classify samples by poll completion and can miss short peaks. An interprocess swap-out preserves the records and withholds the comparison.
* Two reversed pairs can expose order dependence. They do not establish a p95, change the original decision, qualify a profile or prove an application speedup.
