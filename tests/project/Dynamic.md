# Private dynamic decoding experiment

This opt-in build adds one foreground pickup while an agent is decoding.
It inherits the [live pilot](Live.md) grants, single lane, 2,560 MiB KV
ceiling, 112.5 MiB foreground reserve, one waiting ticket, release rules
and publication lock. The existing live command still serves late arrivals
after terminal drain. The dynamic command has its own research flag, private
entry and test registration. No persisted or externally supplied continuation
is supported.

## Reproduce

Run model-free checks in this worktree.

```sh
bash tests/project/check_dynamic.sh
```

The C++17 test uses the production segment template with synthetic token
feedback and an instrumented two-entry CPU ring. It covers every output
limit from 1 through 256, every possible integer arrival for each limit,
uninterrupted runs, EOS around the pending step, cancellation, re-entry
and injected failures. It checks positions, seed tokens, emitted order
and the absence of speculative writes past a yielded ordinal. The Swift
interpreter exercises both widths and malformed boundaries. The Python
tests exercise evidence rejection. None of these tests launches MLX or
checks device parity.

For the separate device proof use the controller's pinned release objects,
workload, model, offline environment and exclusive device queue. The two
environment flags are assertions supplied by the controller.

```sh
bash scripts/project/build.sh "$XCODE" dynamic dynamic
OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OSCILLA_MODEL_DIR="$MODEL" \
  .build/project/dynamic/project-probe "$FIXTURES" 8192 dynamic pilot-01 contract > "$TRACE"
python3 -I -B -S tests/project/check_dynamic.py "$TRACE" --run pilot-01 \
  --refs ../project-cycle2/.build/second/c-smoke-8192-01
```

The optional `OS_PROJECT_COMBINED_ACK=1` handshake works as in Live.md.
Use `--ack` when preserving the final ASCII ready line. Check the exit
status and record the actual binary hash separately. Keep raw inputs and
outputs private. The replay checker pins the four independent 8K control
files 00 through 03 by SHA-256. These cover the two forced agent outputs,
forced private chat and naturally stopped A. It also checks the ordinary
in-process A control, every delivered ID prefix, each active KV digest,
pre/post-state continuity, stale grants, admissions and event order.

## Boundary and state

The reader polls the original evaluated layer boundaries. While the window
remains open, a synchronized prompt-ready poll follows the final logits and
all private K/V evaluations, before the first ID. It appears as layer 40 at
the complete prompt length. During native generation a successful token
delivery checks for a waiting request. The first ID precedes all GPU decode
submissions. At later IDs one future step can already have been issued.
The ring stops accepting work, delivers that step once if still authorized,
then finishes. A stop or a cancellation can instead suppress delivery.

The host can claim the ticket only at a synchronized boundary. At the
native boundary the first segment has returned, all commands have drained,
the active decoder flag is clear, and no token callback is running. This
appears as layer zero. The host executes private chat on the same lane with
the outer reservation charged. Recursive dynamic entry stays disabled.
Authorization is checked again before returning to the segment driver.

The driver holds the original prompt, mapping, lifetime and private suffix
on its synchronous stack. Given prompt length n, after delivering k IDs,
the next write uses the last delivered ID as seed at absolute position
n + k − 1. It has at most limit − k steps left. The local feedback ring
restarts at zero, including after a first-ID interruption. The seed never
produces a duplicate callback. The native entry validates a complete public
match or a fully private turn. It accepts no revision of prompt length,
width, ownership or private pitch between segments. The original token
limit, EOS, cancellation or revocation prevents any further segment.
Cancellation and revocation discard the affected candidate. An independent
authorized child can still finish when the parent loses its grant.

## Registered proof

Every time field ending in `_ns` is an absolute monotonic uptime sample,
including the entries of `token_times_ns`. The submission runs on another
thread, synchronized to the stated event. `requested_ns` records detection
during decode. `drained_ns` follows ring completion. `resume_ns` is the
return from private service after synchronization and can occur even for a
cancelled parent. Only `native_resume_ns` marks permission for a second
segment. Replay also requires subsequent parent token callbacks in order.
`native_end_ns` marks the dynamic call's return to Swift. Inapplicable
events are JSON null. The unsegmented reference has no dynamic events.

| Phase | Request | First drain | Expected outcome |
|---|---|---|---|
| seed | A ID 4 | 5 | Shared creation, resume through 64 |
| first | B ID 1 | 1 | Resume from the first prediction |
| reference | A ID 4 | Original stop at 28 | Chat after ordinary generation |
| pending_stop | A ID 27 | 28 | Pending prediction stops generation |
| natural_resume | A ID 4 | 5 | Limit 256, resume and stop at 28 |
| cancel_chat | B ID 4 | 5 | Cancel chat at its fourth ID, resume B |
| cancel_paused | A ID 4 | 5 | Cancel A during chat, retain prior A |
| revoke_paused | B ID 4 | 5 | Revoke B during chat, reject stale grant |
| revoke_chat | B ID 4 | 5 | Revoke chat at its fourth ID, resume B |
| at_limit | B ID 63 | 64 | Pending prediction reaches the output cap |
| prompt_ready | Final layer-39 poll | 64 | Service before any agent ID |

The expected five interrupted and resumed generations exclude the ordinary
reference, terminal cases, lost grants, cancellation of the parent and
prompt-ready pickup. The rendezvous, layer barriers, allocator sampling and
digest work are charged. This is a functional screen. It offers no latency,
process-memory, real-user authorization or production scheduling guarantee.
