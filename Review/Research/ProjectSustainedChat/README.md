# Repeated private chat on one 8K reader

This is an opt-in functional screen. One process loads the model once, validates the owner, performs the original private preload, resets the reader, and opens four consecutive service windows. The [combined workload](../ProjectCombinedCheck/README.md) and [previous sender](../ProjectPathCheck/VETO.md) used separate invocations for each matched observation. The new question is whether repeated service, private retirement and agent replacement all preserve independent histories and measured progress in one session.

## Scope and registration

The parent is project-before-commit at a61274113d180e1e5567b6edd9ad4be4ddcefcc8. [stage.py](stage.py) checks its 0d5d6f2355884f63a13aa3f326a31e6dc7af2ac7ff0477a4e30b4baa3891c440 inventory. It creates a disposable overlay with generated inventory 0645178e3cd275335f8b8fb896e2cc992de248b2ff52cbdbea87b675026f4d1f. Only the isolated veto build adds OS_PROJECT_SUSTAINED. Native math, admissions, decoder, sender thread and application remain untouched. This build requires depth one, precommit recheck, warm setup, ACK, the exact 8K label and arm. Its only fixtures are the existing 22-case synthetic manifest, with the original A, B and 128-ID private ticket. The same token lists, first natural stop and active cache digests must match the pinned [natural controls](../../docs/prefill/project-cycle/evidence/stop-8192) 03, 04 and 05. A and B each emit 28 IDs and the standalone ticket emits seven. The prediction ceiling stays 64.

| Index | OS_PROJECT_SUSTAINED | Work within one process | Purpose |
|---|---|---|---|
| 0 | cancel | A, B, A, B with one independent chat each | Cancel the second chat on its fourth callback, verify no chat commit, complete both agents, and prove subsequent regrant and recovery |
| 1 | idle | Four direct private turns | Warm, independently granted comparison by window position |
| 2 | loaded | A, B, A, B with one independent chat each | Require four real interruptions and successful resumptions |

The paired agents become available at the start of their A window. The serial host measures B's wait from that same instant. One real detached producer is created per loaded window. A one-way signal fires at background callbacks 8, 16, 16, 8 respectively. The trial requests zero deliberate delay. The first-text clock starts at that signal, charging any delay before the independent sender submits. Idle starts immediately before direct submission. Each window has its own grant and fresh private turn. A stale sender is challenged after the agent opens, at callback one, or before direct idle submission. The stale attempt must return denied with no begin, delivery, callback or slot. Only the cancellation arm synchronizes with the deliberate external cancellation. Successful arms have no forced pickup, no retry and no rendezvous on a token.

[Inbox.swift.in](Inbox.swift.in) assigns a monotonic publication number as each real commit finishes under the inbox mutex. Epochs disambiguate identical turns. [Reader.swift.in](Reader.swift.in) requires the current lease, authorized lane, bound idle inbox and slot-2 capability with the exact terminal receipt. It drops only a 134-row, zero-prefix, 512-row-capacity private branch, while retaining backing through lock release. Cancellation or unclaimed deferral can retire a grant only if no private branch was published. Stale and replayed retirement must fail. Revocation with outstanding state blocks transfer or reissue. Reader teardown is then required. Agent slots stay authorized and committed during chat retirement. [Control.swift.in](Control.swift.in) challenges old receipts against new grants and audits digests and publication numbers before and after release and at the end. The privileged host retains the previous test receipt privately for that challenge. These are logical state and callback tests, with no assertion of physical zeroization or erasure of previously delivered text.

## Memory and timing

G64 charges 46,080 bytes per stored row. The unmodified 2,560 MiB KV ceiling includes a 2,560-row background reserve. Private capacity is 512 rows. The public prefix is 6,144 rows and each agent tail occupies 2,560 rows. Each completed agent uses 8,219 logical active rows including its prefix. The second A and B process their own original private prompts again while both old tails are still resident. No private token is eligible for reuse. The final two-branch state has 10,294 distinct active rows and 11,264 stored rows. Exact admission requirements include the paused reservation during child service.

| Window | Old committed MiB | Agent requirement MiB | Nested chat requirement MiB | After retirement MiB |
|---|---:|---:|---:|---:|
| A | 0 | 495 | 405 | 382.5 |
| B | 382.5 | 607.5 | 517.5 | 495 |
| A replacement | 495 | 720 | 630 | 495 |
| B replacement | 495 | 720 | 630 | 495 |

The first candidate's temporary 2,048-row chunk and 2,560-row tail do not overlap. The paused candidate is charged during chat but is absent from the child's published allocation until the parent commits. For idle, admission is 22.5 MiB and retained KV is zero after each reset. These counts do not bound process residency or device scratch. The probe records lifetime footprint and RSS watermarks, MLX active, cache and peak bytes before, after each window and at the end. The measured MLX peak resets once after the preload. The existing external sampler may miss short peaks. A single ACK after the final audit holds the reader live for its final sample.

Raw clocks ending in _ns are absolute uptime, normalized by the [existing collector](../ProjectPathCheck/sender_study.py) against process launch. [study.py](study.py) checks ordered delivery, full balanced polls, actual command attempts, drains and native resume, all-slot digests, ownership challenges, cancellation, overlapping KV and memory monotonicity. Per-window report durations include sender delay, pickup, private work, visibility, callback, terminal disposition, background completion from pair availability, grant, cancellation, retirement and the full audit and release interval. The start and end fields retain the process-relative window bounds. Console maxima on unsuccessful attempts include disposition time. The matched comparison is withheld if any successful arm misses, defers, lacks a native resume, fails correctness or has an unsafe resource trace. Backend errors, malformed traces and unintended cancellation terminate capture. The fault control is never a timing comparator. Correct loaded tasks per minute uses eight verified completions over the whole four-window interval including regrant, retirement and audit between windows. Process startup, warmup, final audit, post-report ACK and teardown are outside that interval. Full process time remains in the trace.

## Offline tests

From the project-cycle2 root with the pinned sibling available, use the following command.

~~~bash
R=Research/ProjectSustainedChat
python3 -I -B -S "$R/test_study.py" --base ../project-before-commit --swift -v
~~~

Omit --swift to skip the interpreter and typecheck. The source checks derive the Swift definitions from only the pinned flag assignments and mode switch in the staged Bash recipe. [fake.py](fake.py) runs one Swift 5 interpreter script in an isolated temporary directory. It uses the actual staged inbox, deadline sender, conditional release, observations and receipt code, plus [inert slots](Fake.swift.in), synthetic input lengths, and scripted public reference outputs. Only the fake scheduler waits to guarantee a pickup. It neither links MLX nor opens a checkpoint. Tests cover zero-output refusal, same-grant duplication, authority loss, replay, cancellation, recovery, stale generations with equal payloads, wrong admission, time ordering, changed polls or ring work, late and deferred tickets and source provenance. CPU results are structural evidence only. The replay package needs the original Research dependencies and public evidence. The full isolated source and interpreter tests also require the pinned native sibling.

### Build regression

The first attempted build lacked InteractiveProducer.finished(by:) and LiveInbox.idle. Both helpers previously required OS_PROJECT_RELIABLE. The original fake had that extra define, which masked the failure. The revised overlay exposes just those helpers under either OS_PROJECT_RELIABLE or OS_PROJECT_SUSTAINED and leaves the reliable-only command disabled. The tests use exactly the Swift definitions in the staged veto mode. A separate-file model-free Swift typecheck requires both diagnostics with the old guards and success with the revised guards. All eleven tests passed. Full host compilation and physical execution are separate checks. Keep the failed build log and use a new destination.

## Operator-only integration

Use the external exclusive AC queue, approved tokenizer environment, existing Release dependencies and fixture set from [CombinedCheck](../ProjectCombinedCheck/README.md). Use absolute paths and previously unused private destinations for OUT, D and SEALED. The pins for stage.py and study.py are 8e99b21d30d535b504714fbe0caa0914a2e94cfe13cedf0476708326fd9bfed5 and 2edff4416b675fea7bde9f70cbc439f0b78de2d07a869098ce25df229e226596. The init plan independently records the executable, native inventory, probe configuration, collector hashes, model and reference inputs.

~~~bash
set -eu
R=Research/ProjectSustainedChat
BASE=../project-before-commit
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT"
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" sustained veto
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT" --check
sustained_probe() {
    bash "$LOCK" "$PYTHON" -I -B "$R/study.py" "$@" --tokenizer "$TOKENIZER" \
        --native "$OUT" --model "$OSCILLA_MODEL_DIR" --fixtures "$F" \
        --binary "$OUT/.build/project/sustained/project-probe"
}
sustained_probe init "$D" --n 8192 --profile screen > "$D.begin"
PIN=$(tail -1 "$D.begin")
# One new index at a time in order 0, 1, 2.
sustained_probe run "$D" --pin "$PIN" --index "$I"
"$PYTHON" -I -B "$R/study.py" partial "$D" --tokenizer "$TOKENIZER" --pin "$PIN"
# After all three valid receipts.
"$PYTHON" -I -B "$R/study.py" seal "$D" "$SEALED" --tokenizer "$TOKENIZER" --pin "$PIN" > "$D.stamp"
"$PYTHON" -I -B "$R/study.py" replay "$SEALED" --tokenizer "$TOKENIZER" --stamp "$(cat "$D.stamp")"
~~~

Review each receipt before proceeding. Stop on a wrong output, wrong cancellation or grant, missed pickup, sampler miss, swap, >=12 GiB on any monitored peak, changed environment, missing receipt or interruption. Keep all failed evidence and never rerun a spent index. Keep both registration and registry pins independently. The test can show four repeated private turns with two serial agent slots and one immutable prefix. It cannot establish a p95, steady-state drift over longer runs, independent user behavior, conversational continuation, arbitrary arrivals, hardware headroom, or production suitability. The ten-percent comparisons are descriptive per-window observations. Fixed order, repeated synthetic inputs and diagnostic overhead limit interpretation.
