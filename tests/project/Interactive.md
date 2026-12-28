# Asynchronous private foreground pilot

This opt-in host uses the [dynamic decoder](Dynamic.md) unchanged. The new
build defines `OS_PROJECT_INTERACTIVE`. It adds a one-way notification at
the instant an admitted background request opens its accepting window.
There is one producer thread with a foreground sender and the pinned
private IDs. It cannot issue grants or access either agent's model or KV.
Only the reader lane runs MLX and native decoding. There is no blocking
handshake, sleep or producer wait in an ID, poll or publication callback.

## CPU checks

```sh
mkdir -p .build/interactive-cpu/modules
cat Research/ProjectSession/LiveInbox.swift Research/ProjectSession/InteractiveProducer.swift \
  tests/project/InteractiveProducerTests.swift |
  swift -swift-version 6 -module-cache-path "$PWD/.build/interactive-cpu/modules" \
  -DOS_PROJECT_INTERACTIVE -DOS_PROJECT_DYNAMIC -DOS_PROJECT_LIVE -
python3 -I -B -S tests/project/check_interactive_test.py
```

The Swift checks use real threads and the actual inbox with invented IDs.
They exercise timer and ordinal signals, a missed ordinal, one
off-window result and 100 submission races at terminal drain. Python uses
synthetic traces covering both lengths, both agent windows, direct and
deferred paths, and corrupted timing, KV or output evidence.

## Private device trial

Use the external queue controller, offline environment, pinned checkouts,
checkpoint and original synthetic stop fixtures. Each invocation is a new
process and emits one JSON record. The flags are assertions by the
controller and do not acquire the device.

```sh
bash scripts/project/build.sh "$XCODE" interactive interactive
OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OSCILLA_MODEL_DIR="$MODEL" \
  .build/project/interactive/project-probe "$FIXTURES" 8192 interactive pilot-01 deadline 250 > "$TRACE"
python3 -I -B -S tests/project/check_interactive.py "$TRACE" --run pilot-01 \
  --refs ../project-session/docs/prefill/project-cycle/evidence/stop-8192
```

Select N=8192 or 32704 with the matching stop-N folder. Balanced widths
are 2048 and 2044, and public caps are 6144 and 30660. Agents A and B
have different suffixes. Private chat uses only its 128 or 160 own IDs.
Every answer stops at the first 151643 or 151645, inclusive, or 64 IDs.
Use a unique ASCII run label of 1–64 letters, digits, underscores or
hyphens. Register all conditions before measurement.

| Mode | Integer parameter | Trigger |
|---|---|---|
| alone | 0 | Authorized direct private dispatch, no agent or producer |
| deadline | 0–120000 | Milliseconds after A's funded window opens |
| decode | 1–64 | One-way notification at the chosen A callback, counting from 1 |

The producer waits for the initial notification and, for a deadline,
parks until the absolute monotonic due time. OS scheduling delay is
recorded. If A stops before a selected callback, the host sends a
`missed` notification after A returns. The request still runs. This
condition cannot count as an A decode interruption.

Both loaded agent intents are timestamped before A starts. B stays in the
host queue until A returns. The host makes one nonblocking producer check
between agents. A ticket reaching B's accepting window is labeled
`agent_b`. A ticket arriving between windows or after terminal drain
can be deferred. A definitive, unstarted, off-window deferral permits
exactly one direct authorized attempt, before B if the reply was already
available, otherwise after B. The original receipt, its disposition and
the entire delay remain in the record. If necessary the reader joins the
producer only after both agents return. There is no retry after admission,
failure or revocation. Never drop missed, deferred, late or failed runs.

The optional `OS_PROJECT_COMBINED_ACK=1` sends a final ASCII ready line.
Reply with `x` or EOF within five seconds. Include `--ack` when preserving
that line. The reader retains the measured state through this sampling
handshake, then explicitly forgets the session. Require successful exit
and preserve the exact binary hash independently.

## Clocks and replay

Every `*_ns` field contains an absolute monotonic uptime timestamp, or an
array of those timestamps. An absent event is JSON null.

- `clock_ns` precedes the host queue. The checkpoint, model, tokenizer
  and grants have already been prepared. `opened_ns` is the actual start
  of A's accepting interval after KV admission. `signal_ns` is the host
  notification. Only timer runs have a `due_ns`.
- `submit_ns` immediately precedes the initial sender call, or direct
  preparation when alone. `received_ns` is creation of the original
  receipt under the mutex. `reply_ns` follows return to the submitter.
  `outcome_ns` is that receipt's terminal transition. A deferred receipt
  finishes before the separate direct request begins.
- Each job has its own `enqueued_ns`, `received_ns`, pickup `begin_ns`,
  receipt delivery `token_times_ns` and observer entry `callback_times_ns`.
  Chat's enqueue clock always retains the initial submission. `first_ns`
  and `last_ns` are the endpoints of receipt delivery. `first_callback_ns`
  is the first observer entry and `visible_ns` the first completed decode
  of nonempty, nonreplacement text. These are host observations, independent
  of any UI. Job `gate_ns`, `end_ns` and `return_ns` follow the active
  cache digest, publication and return respectively.
- The dynamic poll list ends at pickup or terminal drain. Only `phase=decode`
  requires a true continuation with later agent callbacks. Layer 40 is
  the prompt-ready poll. A pickup after a final stop is `terminal`.
  The reader's return from chat and native resume are distinct events.
- Top-level `end_ns` includes original service and any deferred retry.
  All jobs include non-production active-cache hashing, callback timing,
  first-visible tokenization and reservation accounting. The final
  all-slot check follows service and precedes `audited_ns`. The process
  footprint must be measured separately from peak MLX or planned KV.

The standalone checker pins independent 03/04/05 records per length.
Its `verify(row, refs, run)` accepts three trusted dictionaries in A, B,
chat order with prompt digest, generated IDs, active count and KV digest.
The collector must additionally bind length, label, mode, parameter,
binary and exit status to registration. A 32K A agreement preserves the
prior incorrect answer. Matching that reference demonstrates parity and
does not count as a successful recovery.
