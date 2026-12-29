# Private parent clock and replay for three backends

This study connects the [child adapters](../ProjectBackendClocks/README.md) to a common parent receiver and decoder. Only the eight previously published [M5 inputs](../ProjectBackendQuality/README.md) are in scope. The operating system arm is the original reader. The M4-tuned arm is excluded. No model, checkpoint, child build, timing result or new hardware permission is supplied here.

## Fixed panel

There are 48 positions. Each policy gets the original archive order with the M4-tuned entries removed. The original slot index and the new sequence number are separate fields. Every launched request gets its own process and one empty-session generation. All policies use the same prepared prompt digest, YaRN setting and 64-ID cap.

| Sequence | Input IDs | Policy | Admissible launches |
| --- | ---: | --- | ---: |
| 0–11 | 8192 | Forced | 12 |
| 12–23 | 8192 | Natural | 12 |
| 24–35 | 32704 | Forced | 8 |
| 36–47 | 32704 | Natural | 8 |

The **12 GiB exclusive** process limit has no override. The registered 32K MLX-LM peaks already exceeded it on all four documents (14.38–14.97 GiB). Sequences 26, 27, 30, 35, 38, 39, 42 and 47 retain an explicit `over_budget` disposition with the archive's sampled bytes. These positions read the registration, decoder and public records only. No engine, model shard, host command, proxy time or answer credit is used for them. This leaves no matched three-way result at 32K.

A fully accounted panel has 40 processes and eight exclusions. The collector refuses the long phase until all short entries verify. Wrong, capped and drifting responses remain observations. The first execution, budget or custody failure stops the panel. All groups retain four scheduled requests and 21 scheduled fields. The report distinguishes observed failures, prior exclusions and unrun positions. An interrupted attempt with only its start marker consumes the slot with unknown duration. Do not retry it.

## Clock and score contract

* Preparation, preflight, prompt generation and opening the shared tokenizer precede the clocks. Parent monotonic time starts immediately before process creation. The parent creates a private AF_UNIX stream socket pair, inheriting only one extra descriptor into a new process session. Stdout and stderr are discarded. The line parser requires the exact engine, policy, length and approved prompt digest before GO. It accepts indexed ID lines followed by one drain, EOF and successful reap. Replay independently reconstructs all successful raw line bytes and verifies their hash, indices, order, stop boundary, rendered prefixes, clocks, cache cursor and original wire verdict.
* Engine elapsed time starts after GO. The child delivers an ID at the Swift token sink, MLX-LM iterator yield or llama.cpp host greedy result. Host launch and GO offsets include IPC. The first visible text clock ends after decoding a nonblank prefix before any incomplete replacement suffix. It excludes UI display. Prepared host intervals subtract GO only from parent timestamps. Reap and queue drain are distinct. The OS adapter has no cache cursor. MLX can be one row ahead.
* A correct completion requires all expected fields in order, visible text and a first stop ID 151643 or 151645. A stop ends the answer at host receipt. A cap ends at final prefix decode. Stops and later forced IDs never enter rendered text. Forced and natural endpoint times remain separate. Forced decode covers exactly 63 additional ID deliveries per complete run. Only complete groups get summed TTFT, answer and forced decode intervals. Per-answer conditional wait lists omit failures, which remain in the denominator. Paired prefix drift and agreement with historical predictions are descriptive. Neither changed quantization nor changed execution is assumed equivalent.
* Status `complete` means every position was accounted for. A guard failure preserves the raw answer verdict and denies credit. There is no release, quality, speed, energy, sustained-capacity or live dispatch decision. Host and child timestamps cannot be subtracted across clock origins. This instrumentation differs from the original uninstrumented runs.

## CPU checks and dependencies

Run from the checkout root with Python 3.10+.

~~~sh
R=Research/ProjectBackendObserver
python3 -I -B -S "$R/test_observer.py" -v
~~~

Tests use dummy numeric decoding, tiny isolated Python children, simulated resource samples and synthetic receipts based on public output IDs. They cover fragmented and batched IPC, malformed or noncanonical lines, bad readiness, exit after drain, abort while silent, spawn failure, timeout accounting, stopped versus capped scoring, skipped costs, replay drift, missing records and one-shot seals. They invoke no native backend or device monitor. The scripts write temporary test records only inside this folder.

Public replay needs these two Python sources, ProjectBackendClocks/wire.py, ProjectBackendQuality/review.py, its 36 pinned public inputs and the approved tokenizer.json with tokenizers 0.22.2. The tests and private launch also need scripts/first_read/backend_verify.py. Launch regenerates the archived document in memory with this digest-pinned verifier and the system web2 dictionary. It checks the full prepared array, positions and target list, writes a private canonical input to a temporary directory, and rechecks the file after the child exits. No prompt file or private path is needed to replay. The public decoder input SHA-256 is aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4.

## Private prerequisites

Only the authorized operator with the existing exclusive M5 Pro AC queue performs the following procedure. The operator independently verifies linkage, bundled resources, the Python environment and all dynamic dependencies before registration and every attempt. The external manifest must be sorted compact ASCII JSON with one final LF, no paths and exactly these keys.

~~~json
{"dependencies":"RECEIPT_SHA","llama":"LLAMA_EXE_SHA","original":"OS_EXE_SHA","python":"RESOLVED_VENV_PYTHON_SHA","schema":1,"stage":"aeedc73b8d9edaefc8d2abd2ceec94055aa0b74fdaef04aba64411b95c94da66"}
~~~

All four placeholder values mean lowercase SHA-256 of the indicated file. `dependencies` binds the operator's independently verified receipt. Its content and the linkage of a native image to its source cannot be proven by this observer. Keep the approved manifest SHA outside the evidence. Never use uninstrumented executables. The overlay directory must contain the unchanged stage.json and four generated sources. The MLX script is taken directly from this overlay.

Use absolute canonical paths. BACKEND is the approved pbench/backend containing the pinned GGUF, requirements.lock, build/bin libraries and venv/bin/python. PROFILE is the aligned 128K affine4 model directory. The collector hashes both native executables, the resolved interpreter, stage and source files, the original GGUF and dylibs and the ten aligned checkpoint inputs before each launch. Only the approved in-directory dylib aliases and the venv interpreter can be symlinks. The collector checks file identity stamps afterward. The outer dependency receipt must also check MLX 0.33.0, MLX-LM 0.32.2 and the installed native resources. These checks assume private, immutable inputs throughout.

The supervisor requires 48 GiB Apple M5 Pro, AC power, zero new swap-outs and two CPU idle readings ≥65% with GPU use ≤15%. Replay recomputes dirty minus swapped plus clean and reclaimable, increases the mapped contribution by any additional wired bytes, and takes the maximum with total wired. A sampled value ≥12 GiB ends the study. Wall versus monotonic skew ≥100 ms fails. Sampling cannot rule out transient peaks or establish energy use.

Version 2 records footprint dispatch in `starts` and completion in the first column of `samples`, in parent monotonic nanoseconds from launch. Dispatch must follow launch or the preceding completion by at least 750 ms. The final dispatch can instead have one failed return in `miss`. The first exit observed by either thread sets the coverage boundary. This is an upper bound on actual child lifetime. The observer can still be reading buffered messages when the sampler reaps the process. Observer elapsed time includes delivery and the final wait.

At least two readings must complete by that exit boundary. No gap between launch, credited completions and that boundary may exceed 1.5 s. One in-flight reading may finish up to 250 ms after the boundary. Replay reports it separately as `late_samples` and only includes it in the conservative safety maximum `peak_bytes`. It earns no coverage and does not enter `live_peak_bytes`. A failed poll must finish after drain within 250 ms of observed exit, with the child confirmed exited. A poll launched after exit cannot qualify. A sampler still running four seconds after the stop request leaves the attempt marker terminal. Earlier clock-only registrations cannot enter a version 2 replay.

The child deadline is 1,500 seconds including launch and exit. Polls check abort during receive and between buffered messages. SIGINT, SIGHUP and SIGTERM request cancellation. On abort the parent signals the new process group while its direct child is live and bounds each wait for reap at three seconds. A failed wait leaves the start marker terminal. The supplied programs must run in-process with no worker descendants. The operator's outer supervisor must own the lock, watchdog stalled process creation and callbacks, and ensure cleanup after a parent crash. The queue flags alone grant no authority.

## Registration and launch

Use Bash. LOCK is the existing serialized launcher, PY the approved interpreter with tokenizers, D a new absolute directory under .build with an existing private parent. M and MP are the approved manifest and its independently retained SHA-256. S is the original clock overlay. OS_EXE and LLAMA_EXE are the two instrumented native executables. Keep logs, the printed study pin and all reports outside D.

~~~sh
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
R=Research/ProjectBackendObserver
CMD=("$PY" -I -B "$R/observer.py")
ARGS=(--manifest "$M" --manifest-pin "$MP" --stage "$S" --original "$OS_EXE"
      --llama "$LLAMA_EXE" --backend "$BACKEND" --profile "$PROFILE")
T="$PROFILE/tokenizer.json"
PIN=$(bash "$LOCK" "${CMD[@]}" init "$D" "${ARGS[@]}")
printf '%s\n' "$PIN" >"$D.pin"
~~~

Execute one registered sequence at a time. Set I to 0 through 23 in order. Inspect status for `observed=24` and `terminal=null` before choosing to continue with 24 through 47. Use the same command for archived exclusions. Stop on a failure. The fsynced start marker precedes process creation. A terminal row, orphan start or seal blocks subsequent work.

~~~sh
bash "$LOCK" "${CMD[@]}" run "$D" "${ARGS[@]}" --pin "$PIN" --index "$I"
"${CMD[@]}" status "$D" --tokenizer "$T" --pin "$PIN"
~~~

Seal once, after confirming nothing is running. A partial or failed panel still yields a seal and report with nonzero status. Keep it. Retain the `evidence` SHA outside D as STAMP. Replay reads only the sealed records and public dependencies described above. Replayed JSON must match the sealed report byte for byte.

~~~sh
"${CMD[@]}" seal "$D" --pin "$PIN" --tokenizer "$T" >"$D.report"
"${CMD[@]}" replay "$D" --pin "$PIN" --tokenizer "$T" --evidence "$STAMP" >"$D.replayed"
cmp "$D.report" "$D.replayed"
~~~

For an offline caller, load replay.py through runpy.run_path, call `_, decode = api["tokenizer"](tokenizer_path)`, then `api["replay"](absolute_folder, pin, evidence, decode)`. CLI replay supplies the pinned decoder itself. The callback form also supports synthetic tests. Independent pins attest bytes only and cannot establish hardware provenance.
