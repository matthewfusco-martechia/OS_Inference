# Cancelling a ticket transferred between two agents

The [32K transfer study](../../docs/prefill/project-cycle2/evidence/t-edge-32704-02/verified.json) tested a successful handoff. This separate regression asks whether a ticket cancelled in the gap or during B leaves both original agents intact. The 32K G64 answer for A remains incorrect. Matching that answer tests continuity only.

## First build failure

The first isolated build stopped before registration or model loading. Swift rejected a `fileprivate` extension on the private `InteractiveRun` class. The original source stage was `84f08e55a1175cd6f8c7388e45a81ac8713a774a24f9fbf0313c8fc8d19da492`. The replacement inherits the type’s access. It changes no ticket behavior, benchmark inputs or thresholds. Use a new build directory and retain the failed build separately.

## Protocol

Each child receives the original authenticated synthetic fixtures, an empty reader and three fresh grants. A and B use their own original prompts and slots. A creates the immutable 30,660-row prefix and B must reuse it. The private 160-token ticket cannot share any rows. The reader uses the existing 2,560 MiB KV limit and 112.5 MiB foreground reserve.

The real detached producer waits for ordinal 64. Agent A stops naturally after 21 predictions. The missed signal fires when the agent returns. For this test alone, the host waits up to five seconds in the gap for that same producer to complete its single submission. It requires an authorized, pending item matching the original receipt before opening B. A missed or late submission fails the test. The host injects cancellation through that receipt on the serial lane. It never invokes the model from a callback.

| Command after `project-probe FIXTURES 32704` | Expected private outcome | Final slots |
|---|---|---|
| `transfer-cancel transfer-32704-00 success 64` | B picks up the original ticket at layer 1 and serves all seven IDs | 0, 1, 2 |
| `transfer-cancel transfer-32704-01 cancel-gap 64` | Cancel before preparing B, no foreground admission or delivery | 0, 1 |
| `transfer-cancel transfer-32704-02 cancel-four 64` | B picks up the ticket at layer 1, then delivery 4 triggers cancellation before publication | 0, 1 |

For each command require all 21 A and 28 B predictions and active branch hashes to match [direct A](../../docs/prefill/project-cycle/evidence/stop-32704/03.json) and [direct B](../../docs/prefill/project-cycle/evidence/stop-32704/04.json). Compare the successful ticket and the four delivered IDs to [direct chat](../../docs/prefill/project-cycle/evidence/stop-32704/05.json). Count 158 delivered IDs if all checks pass, of which four belong to a cancelled turn. Only seven turns may publish state. B retains 1,675,100,160 bytes of total KV after success and 1,651,507,200 after either cancellation. Both attempted in-service tickets consume the full chat allocation at admission.

## Receipt

The original process handshake emits one JSON line, writes `ready`, then waits for the collector's `x`. A clean exit also requires a post-ACK check of the same terminal receipt, a single lease removal and revocation. Event clocks ending in `_ns` are absolute monotonic timestamps before collector normalization. The added `probe` record includes the requested fault, wait start, join and queue observation, the 5,000 ms bound, actual cancellation timestamp if any, receipt identity, detached submission, submission and retry counts, resolution, publication and idle state.

The original `between` field records a successful transfer only. The extra `probe.transfer` reads the original job's transfer record under the inbox lock and also covers the cancelled fourth delivery. The gap cancellation has neither transfer record. It has no private admission or callback times. Both cancellations report `cancelled`, resolution `refused`, no gate, no private digest and no slot 2 in the live audit. The probe counts each submission and either path to a fresh foreground attempt. It refuses any direct retry.

These checks cover one deterministic handoff and two injected faults. They do not measure user latency, prove physical erasure or cover arbitrary cancellation races. Extra synchronization and receipt inspections are confined to this experiment. The reader, producer, numerical kernels and public API remain unmodified.

## Reproduction

Run from the research root. The tests check the published controls, source identities, disabled path, scheduling and accounting offline. They do not compile Swift or execute the model.

~~~sh
R=Research/ProjectTransferCancel
BASE=../project-safe-transition
python3 -I -B -S "$R/test_stage.py"
python3 -I -B -S "$R/test_stage.py" --base "$BASE"
python3 -I -B -S "$R/stage.py" --base "$BASE"
~~~

Use native revision `3e51caaa6cb02ba5a5416d4cb3b7f8c5c8bd5396` with source SHA-256 `9c1da3245ad1fede6f5e149a682fced2d4172b8b2d9708f4b1eafdb86f9b9a66`. The parent plan pin is `3f0b825985f5c41283cc6a4489289756e0e1c5fc8e5043a4ede246a1e696fbae`. Require stage SHA-256 `047ac5770a5027acd051e332838e5ca8db5dfdb18c24d7d6acf9a7e0eca3c957` before and after compilation.

For supervised use only, choose a new private directory under `.build` as SLOT. Use the existing exclusive launcher LOCK and pinned Release dependency directory XCODE. The generated builder selects the handoff mode with the additional `OS_PROJECT_TRANSFER_CANCEL` compile guard. It writes only to the isolated build slot.

~~~sh
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$SLOT"
bash "$LOCK" /bin/bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$SLOT" --check
~~~

Use the independent collector with `$SLOT/project-probe`. Preserve the original offline checkpoint, fixture, power, swap and sampling checks. The child requires OS_PROJECT_HANDOFF, OS_PROJECT_COMBINED_ACK, OS_REQUIRE_POWER, OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE, HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE set to 1, along with OSCILLA_MODEL_DIR. Leave OS_PROBE_TIMING_ONLY and OS_RESEARCH_ARCHIVE absent.
