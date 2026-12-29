# Private foreground interruption regression

This opt-in probe targets the terminal-receipt handling in 56630cc. The separate
native checkout is codex/project-sender-device at
3e5e94c5d85d592a03525638dedffca9dcb43831. A build with the probe disabled
keeps the original failure path. The checker uses the existing [sender study](../ProjectPathCheck/sender_study.py),
lock, foreground preload and full reset, depth-one precommit check, sampler,
ACK and frozen natural controls. There are no changes to earlier registrations.

For each of 8192 and 32704, register exactly three independent processes. Each
queues the same two synthetic agents. A signals the detached private sender at
callback 8. The receiver must interrupt and resume A, take the existing
receipt before B begins and deliver B without another submission.

| Index | Terminal status | Required private deliveries | Committed slots |
|---|---|---|---|
| 0 | served | All seven IDs with the original active digest | A, B and private chat |
| 1 | cancelled | Four IDs, then receipt.cancel() | A and B |
| 2 | failed | Four IDs, then receipt.failConsumer() | A and B |

The two faults use another thread and the actual private receipt. The fourth
delivery waits for that action to finish. Only the two intended terminal
errors may produce a diagnostic row after the normal host rejects publication
and checks both agents. Zero exit in those arms records the expected fault.
Each has chat_served=false, no commit gate or usage, no chat digest, and no
retry. Unexpected outcomes, direct fallback or an arrival outside A's decode
window must fail the contract. Keep any incomplete attempt for review.

Every agent must match the independent 03/04 natural IDs and active state.
The private turn must match the same length's 05 reference or exactly its
first four IDs. The known incorrect answer from A at 32704 remains a task
error. A complete replay should report six matched agent states, 168 or 147
matched agent IDs, one served chat, one cancelled chat, one failed chat and
eight partial IDs. The partial IDs earn no answer credit. A clean contract
also requires zero missed polls and swap-outs and sampled residency below
12 GiB. Process sampling can miss a brief peak. The extra audits and forced
callback rendezvous preclude latency, throughput or release claims.

## Model-free checks

Run from project-cycle2. The Swift test interprets the actual inbox and
producer with synthetic IDs. The Python tests use the pinned controls and
invented clocks, including wrong slot, retry and receipt mutations.

~~~bash
S="$(cd ../project-sender-device && pwd)"
(cd "$S" && bash tests/project/check_sender_trial.sh)
python3 -I -B -S Research/ProjectSenderDevice/test_device.py -v
~~~

## M5 Pro result at 8,192 tokens

[The three captures](../../docs/prefill/project-cycle2/evidence/sender-contract-8192-01/verified.json)
took 81.37 seconds in total, excluding queue waits. Each process kept the
original agent predictions and both active cache digests. Every agent
answer matched all four required fields. The seven-ID chat answered
correctly once. Neither partial reply earns a completed-task credit.

| Terminal event | Chat IDs delivered | Committed slots | Correct agent replies | Samples | Sampled peak |
| --- | ---: | --- | ---: | ---: | ---: |
| Served | 7 | A, B, private chat | 2/2 | 39 | 9.50 GiB |
| Cancelled | 4 | A, B | 2/2 | 36 | 9.47 GiB |
| Consumer failed | 4 | A, B | 2/2 | 24 | 9.50 GiB |

No missing polls or swap-outs were observed. A short peak could still
fall between samples. The smoke test verifies recovery from these two
private interruptions on one synthetic project. It does not cover an
engine failure, a revocation during the next batch, or general chat
latency. Keep production settings unchanged.

## Supervised collection

Use the absolute paths in the [combined setup](../ProjectCombinedCheck/README.md)
for LOCK, XCODE, PY, M, T and F. Use a new private capture directory D and a
new sealed directory OUT for each size. The collector sets all per-process
flags, including OS_PROJECT_SENDER_DEVICE. The launcher provides exclusion.

~~~bash
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
S="$(cd ../project-sender-device && pwd)"
(cd "$S" && bash "$LOCK" bash scripts/project/build.sh "$XCODE" sender-device sender-device)
R=Research/ProjectSenderDevice/device.py
P="$S/.build/project/sender-device/project-probe"
N=8192
bash "$LOCK" "$PY" -I -B "$R" init "$D" --n "$N" --profile contract --native "$S" \
    --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
~~~

Retain the printed PIN outside D. Stop at the first failed command and keep
the evidence. Do not retry or replace an index.

~~~bash
(
    set -e
    for i in 0 1 2
    do
        bash "$LOCK" "$PY" -I -B "$R" run "$D" --index "$i" --pin "$PIN" --native "$S" \
            --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
    done
    "$PY" -I -B "$R" partial "$D" --pin "$PIN" --tokenizer "$T"
)
~~~

Seal a complete capture and retain the printed STAMP separately for replay.
Use the same binary with fresh directories and a new registration at N=32704.

~~~bash
"$PY" -I -B "$R" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~
