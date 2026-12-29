# Host clocks for a future three-configuration comparison

This source overlay adds observation points to isolated copies of three existing harnesses. It authorizes only the eight already published prompt digests in [the M5 scorecard](../ProjectBackendQuality/README.md). It contains no prompt generator, model loader of its own, build tool, launcher or registration. No measurement took place. The older scores remain unchanged.

## Boundaries

Each child verifies the digest of the actual prepared integer array, serialized as compact JSON without a newline. It reports readiness after loading and waits for one local GO byte. Each engine emits its own elapsed **nanoseconds** after GO. The common parent records separate offsets in nanoseconds from immediately before process creation.

| Engine | Before the engine timer | First and subsequent IDs | End marker |
|---|---|---|---|
| Original OS, affine4 | Initialized Swift session and prepared IDs | TokenSink entry before the existing natural-stop check, on DispatchTime uptime | Synchronous generate return, after the native queue finishes |
| MLX-LM, affine4 | Evaluated model and IDs, initial synchronization | Integer yield from generate_step on perf_counter_ns. Empty cache creation is timed | Generation stream synchronized. Cache may be one token ahead of delivery |
| llama.cpp, Q4_K_M with q4_0 | Context allocated, empty cache verified, no warmup | Return from the original step after host greedy selection on steady_clock | llama_synchronize after the final ID |

In measured mode only, OS skips its internal text rendering. All three send IDs to one already loaded parent decoder. Child clocks cover processing from prepared input. The parent records both launch-to-event offsets including startup and GO-to-event durations including local transport. Never subtract a child timestamp from a parent timestamp. The replay checks that each elapsed child interval fits within its containing parent interval. The first complete nonblank prefix is timestamped after the decoder returns, ignoring an incomplete replacement-character suffix. This is host text availability. Display, UI and waiting for a queue slot are unobserved.

`natural` stops after delivering the first 151643 or 151645, inclusive, or at the 64-ID cap. `forced` delivers all 64. The observer never renders or scores a stop or anything after it. A capped exact response remains visible as exact, with zero stopped-completion credit. For stopped answers, launch-to-answer ends when the host receives the stop. A cap without a stop ends at the last prefix decode. The child finish marker and process reap are separate. A successful natural answer is never reconstructed from forced timing.

## Portable checks

The optional Mac check also requires the existing private M5 build dependencies. Run `python3 -I -B -S Research/ProjectBackendClocks/check_types.py --source . --pbench "$PB"` from the research root. It compiles a temporary Swift module, type-checks the command and checks C++ and Python syntax. The generated source digest was `aeedc73b8d9edaefc8d2abd2ceec94055aa0b74fdaef04aba64411b95c94da66`. No instrumented engine is linked or run by this check.

From the research root, use Python 3.10+ with the frozen ProjectBackendQuality reader and its 36 public files, including backends/plan.sha256. The tests replay archived output IDs through a synthetic numeric decoder, use fragmented in-memory records and check the Python sender with a stub descriptor. They create no processes and use no real prompts or hardware.

~~~sh
R=Research/ProjectBackendClocks
python3 -I -B -S "$R/test_wire.py" -v
~~~

The optional source check needs the private checkout containing the exact four harness sources pinned in stage.py. Never publish those files or the generated copies with the portable checker. The source check regenerates proposed files in memory only. The final command below is optional for a future owner with a new private destination below .build.

~~~sh
python3 -I -B -S "$R/test_wire.py" --source "$CHECKOUT" -v
python3 -I -B -S "$R/stage.py" --source "$CHECKOUT"
python3 -I -B -S "$R/stage.py" --source "$CHECKOUT" --out "$NEW_OVERLAY"
~~~

Expected stage receipt SHA-256 is `aeedc73b8d9edaefc8d2abd2ceec94055aa0b74fdaef04aba64411b95c94da66`. Stage only writes replacement copies of Command.swift, Oscilla.swift, backend_mlx.py and backend_llama.cpp plus a receipt. The generated source needs the corresponding private surrounding source and dependencies. The current Swift source identity does not establish identity with the old measured binary. The C++ observer requires Apple's CommonCrypto headers. Swift and C++ have not been compiled here.

## Future integration

The default mode has neither OS_BACKEND_CLOCKS nor OS_BACKEND_EVENT_FD. Require both flags for measuring. A supervising outer driver would pin the executable, stage, dependencies, checkpoint, tokenizer, prepared prompt, host, order, resource thresholds and single-use launch markers before any run. Use three fresh processes per document per policy, 24 observations per complete policy, under the existing exclusive AC queue. Preserve the same ordered tasks, balancing, model settings, input bytes and budget across arms. The archive's M4-tuned arm is excluded. Different runtimes and the GGUF quantization can produce different answers.

1. Load `w = runpy.run_path("Research/ProjectBackendClocks/wire.py")` and `slots = w["inventory"]()` outside the clocks. The slots keep the original row indices. Use the same previously authenticated tokenizer in all cases. Supply `decode(ids)` equivalent to `tokenizer.decode(ids, skip_special_tokens=True)`. Keep both this decoder and resource callbacks local, quick and nonblocking.
2. Create a private AF_UNIX stream socket pair. Add `w["options"](policy, child.fileno())` to the authorized, offline child environment including OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. Pass only that extra descriptor via pass_fds. Never export raw stdout or stderr. Record `start = time.monotonic_ns()` immediately before Popen and close the parent's child endpoint immediately after launch. On launch failure close both sockets and retain `w["failed"](slot,policy,"spawn",elapsed_ns,None,0)`.
3. The expected original commands are `oscilla probe IDS --kv-bits 4 --max-tokens 64`, `python -I -B backend_mlx.py PROFILE IDS 64 STEP` and `backend_llama GGUF IDS 64 2048 q4_0 --no-warmup`. STEP is 2048 at 8K and 512 at 32K. The environment selects natural stopping or forced continuation. Do not pass a second stop selector.
4. Immediately call `row = w["observe"](proc,parent,start,slot,policy,decode,cancelled=cancelled,safe=safe)`. The adapter owns the parent socket and child wait. It checks cancellation, the supplied resource guard and a 1,500-second process deadline at receive polls and between buffered events. It kills and reaps the single direct child on abort. This is a process cancellation test only. The outer supervisor remains responsible for hard timeouts if Popen or a callback hangs, descendant cleanup and retaining any interrupted attempt. Never retry a started slot.
5. Externally seal each observation with its registration. Use `w["replay"](row,slot,decode)`, `w["panel"](rows,decode)` or `w["paired"](forced_rows,natural_rows,decode)`. A panel needs exactly one receipt per slot and policy, including timeouts, cancellations and failed exits. Paired replay reports same-arm prefix drift and failed pairs separately. Agreement with historical IDs is descriptive. No cross-runtime parity is required or inferred.

The protocol consists of a ready line with engine, policy, length and SHA, one GO byte, one indexed ID line per host delivery, and a final drain line with count, elapsed ns and cache extent when exposed. A successful receipt keeps synthetic IDs and relative clocks, with each event ordered as ID, child elapsed, parent observed, parent decoded or null. Failures keep a bounded reason, count, elapsed time and return status. They receive no credit. Tampering checks require independent seals in the outer study.

No energy, resident-memory, power or sustained-capacity result is inferred. The common outer sampler must still track memory, AC, swap and eligibility per process, using the same threshold and missed-poll policy on every arm. This diagnostic adds callbacks, IPC and prefix decoding. Its raw timing is not interchangeable with the earlier uninstrumented benchmark.
