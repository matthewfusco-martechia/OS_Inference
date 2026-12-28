# Failure recovery for asynchronous synthetic chat

This isolated research command runs only the 8192-token frozen controls.
The ordinary interactive command keeps its 2560 MiB KV limit, its output
format and the existing final receipt handshake.

## Offline checks

From this worktree on a machine with the Swift interpreter and Python 3,
use an isolated module cache. Set REFS to the existing directory containing
the pinned 03.json, 04.json and 05.json natural responses.

    REFS=../project-session/docs/prefill/project-cycle/evidence/stop-8192
    mkdir -p .build/reliable-cpu/modules
    cat Research/ProjectSession/{LiveInbox,InteractiveProducer}.swift \
        tests/project/{InteractiveProducerTests,ReliableInboxTests}.swift |
      swift -swift-version 6 -module-cache-path "$PWD/.build/reliable-cpu/modules" \
        -DOS_PROJECT_RELIABLE -DOS_PROJECT_INTERACTIVE -DOS_PROJECT_DYNAMIC -DOS_PROJECT_LIVE -
    python3 -I -B -S tests/project/check_reliable_test.py --refs "$REFS"
    python3 -I -B -S tests/project/check_interactive_test.py
    python3 -I -B -S tests/project/check_dynamic_test.py

The late ordinal test completes a successful parent first. The separate
failure tests cover an unopened window, an interrupted deadline, cancellation
after taking a receipt, faults after claiming a child, release races and
subsequent publication. The Python fixture uses synthetic timings and the
prior exact outputs. It cannot establish device behavior.

## Optional native reproduction

The device supervisor supplies the matching Release dependency directory,
authorized synthetic fixture directory, model directory and exclusive queue.
Inside that queue run one process and keep its exit status and stdout.

    bash scripts/project/build.sh "$XCODE" reliable reliable
    OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OSCILLA_MODEL_DIR="$MODEL" \
      .build/project/reliable/project-probe "$FIXTURES" 8192 reliable trial01 contract > proof.jsonl
    python3 -I -B -S tests/project/check_reliable.py proof.jsonl --refs "$REFS" --run trial01

An external collector can set OS_PROJECT_COMBINED_ACK=1. It must read the
single JSON record and final ready line, then acknowledge with x or EOF
within five seconds. Use --ack when replaying stdout including that line.
Require successful process exit even after a valid receipt.

The failure command alone uses a 640 MiB KV ceiling. Its A seed needs 495
MiB including reserve. Independent B needs 877.5 MiB after A. Both deadline
and decode producers must terminate on denial without submitting anything.
Shared B then needs 607.5 MiB. Its first private layer poll queues a child.
The second claims the child, then the observer throws. Four trials exercise
plain failure, parent cancellation, cancellation of both jobs and foreground
revocation. Every failure must leave the inbox idle and slot A intact.
Retrying B without a new child prevents a stale reference being hidden by a
new claim. Direct private chat then needs 517.5 MiB. Replay checks recovered
IDs and active cache digests against all three independent responses.
These are KV ledger figures. MLX peak bytes are separate from process memory.
All *_ns clock fields use absolute monotonic uptime. Fault injection,
state audits and retries make this unsuitable for latency comparisons.
