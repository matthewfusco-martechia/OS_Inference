# K32 natural completion on four seen requests

This isolated study uses the four 32,704-ID synthetic inputs from [Fast-02](../../docs/prefill/project-cycle2/evidence/fast-k32-02). The reference and M5 resident-fused prefill paths share the same executable, 4-bit weight profile, YaRN setting, K32/V64 cache, native decoder and two-step queue. Each launch starts a new process and a new session. Files may already be warm. These are instrumented observations with no release, routing or competitive ranking authority.

| Question | First order | Reverse order | IDs including stop | Active rows | Fast-02 fields |
|---|---|---|---:|---:|---:|
| Agent A | 00 reference, 01 native | 08 native, 09 reference | 28 | 32,731 | 4/4 |
| Agent B | 02 native, 03 reference | 10 reference, 11 native | 28 | 32,731 | 4/4 |
| Logbook | 04 reference, 05 native | 12 native, 13 reference | 49 | 32,752 | 7/8 |
| Dictionary | 06 native, 07 reference | 14 reference, 15 native | 56 | 32,759 | 8/8 |

All 644 predicted IDs across 16 processes must equal the archived prefixes through stop. The first 151643 or 151645 terminates delivery. A cap, an ID difference, a changed score, a foreign ticket or a failed guard stops the study. The archived logbook stops after Birch and omits Elm. Reproducing that error passes the parity check and earns zero strict completion credit. Agreement throughout would yield 12 correct stops on four observations of each question, or 3/4 distinct strict answers. The two agents share a project prefix.

After native drain the probe checks the cursor and hashes all 240 active planes at the prompt and natural lengths. The prompt root must equal the Fast-02 prefill root for that question. The natural root must match across both arms and orders. Its logical length is 32,704 plus delivered count minus one. Earlier forced final roots cover 32,767 rows and cannot authenticate a shorter slice. The native queue can already have issued one extra step at stop. It drains without another delivered ID. The check excludes padding and speculative writes outside the active rows. It cannot prove their absence or physical erasure.

## Reading the clocks

All durations use nanoseconds. The existing [socket observer](../ProjectNaturalState/clocks.py) captures every ID before stop suppression, renders each prefix on the host, and checks the full wire digest. The last host answer event is receipt of the stop, or final prefix rendering at the cap. Only verified exact visible stops earn `*_to_credited_stop_ns`. An incorrect answer still consumes time. Cost summaries count every recorded process, show missing, deferred and failed attempts, and withhold complete totals on incomplete arms. The eight paired differences are native minus reference, with null strict-stop differences for wrong or unverified pairs.

- `launch_to_*` begins immediately before spawning the process. `launch_to_ready_ns` includes initialization. `launch_to_submission_ns` ends at the parent GO signal.
- `prepared_to_*` begins immediately before GO. First ID receipt, first nonblank decoded prefix and stop receipt are separate. Visibility means availability to the observer. No display is measured.
- `engine_*` begins in the child after GO, except setup and ready offsets which start at child entry. Native drain, generation return and the host receipt of the drain frame are distinct. The host drain frame precedes the active-cache audit.
- `launch_to_exit_seen_ns` includes the audit and reaches the first observed child exit. `elapsed_ns` includes observer completion and reap. `supervision_ns` also charges preflight, collection setup and postflight. Command setup, earlier evidence replay, final receipt serialization and the outer wrapper are outside this last interval. These overlapping durations should stay separate.

## Reproduction

The portable CPU tests read the public controls and use simulated timings, state and failures. The optional source check needs the original Fast-02 source directory. Both avoid model and device access.

~~~bash
R=Research/ProjectK32Completion
BASE=../project-fast-k32/.build/project/fast-k32-01
python3 -I -B -S "$R/test_study.py"
python3 -I -B -S "$R/test_study.py" --source "$BASE"
~~~

The coordinator runs the following from the project root in Bash. Use the approved exclusive launcher in `LOCK`, the pinned Python environment with tokenizers 0.22.2 in `PY`, and the original aligned 128K profile in `OSCILLA_MODEL_DIR`. If the Fast-02 source is absent, an authorized maintainer with its original pinned inputs can recreate it using `python3 -I -B -S Research/ProjectFastK32/stage.py --pbench "$PB" --out "$BASE"` in the original checkout. The required parent stage SHA-256 is `ef211da71b490b0f26e3e89410e8a28bcd00e2baa56d670b05d479ceaf718976`. An ordinary evidence bundle needs no compiler inputs for replay.

~~~bash
set -eu
umask 077
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
T="$OSCILLA_MODEL_DIR/tokenizer.json"
S="$PWD/.build/project/k32-completion-01"
D="$PWD/.build/second/k32-completion-01"
XCODE=../project-release/Apps/BaselineBench/.build/xcode
test "$(python3 -I -B -S "$R/stage.py" --source "$BASE" --out "$S")" = 115813e4eefd4829a073c30db34febe17c40433e6b9897d27188c29d5ff04f7e
bash "$LOCK" bash "$S/build.sh" "$XCODE"
PIN=$(bash "$LOCK" "$PY" -I -B "$R/study.py" init "$D" --slot "$S")
printf '%s\n' "$PIN" > "$D.pin"
~~~

Both directories must be new, with private parents already present. All 20 Release object digests must match Fast-02. Keep the printed PIN externally before launch. The collector checks both earlier catalog indices, the full Fast-02 replay with K32-02, the executable, source and model digests, AC power, zero new swap-outs, launch load, sampled memory below 12 GiB and a 360-second process limit. Ordinary polls must cover the live interval within 1.5 seconds. One in-flight exit race can be reported separately. Sampling can miss transient peaks.

~~~bash
k32_natural_attempt() {
    local i=$1 rc
    if bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" --slot "$S" --pin "$PIN" --index "$i"
    then
        rc=0
    else
        rc=$?
    fi
    python3 -I -B -S "$R/study.py" outer "$D" --pin "$PIN" --index "$i" --code "$rc" || return 1
    return "$rc"
}
for i in {0..7}
do
    k32_natural_attempt "$i" || break
done
"$PY" -I -B "$R/study.py" status "$D" --pin "$PIN" --tokenizer "$T"
~~~

Review the first eight observations before proceeding. A provisional `run` row shows `missing_outer` until the separate outer status is recorded. An orphan start or nonzero return is terminal. Never retry a started index. Only continue with eight verified and no failure.

~~~bash
for i in {8..15}
do
    k32_natural_attempt "$i" || break
done
SEALED="$D.export"
"$PY" -I -B "$R/study.py" seal "$D" --pin "$PIN" --tokenizer "$T" --out "$SEALED" > "$D.summary"
~~~

A terminal failed prefix may be sealed and returns a nonzero code. Keep the result, including the unattempted suffix. A successful prefix with no terminal failure cannot be sealed. Retain the report's `evidence` digest independently as `STAMP`.

~~~bash
"$PY" -I -B "$R/study.py" replay "$SEALED" --pin "$PIN" --tokenizer "$T" --evidence "$STAMP" > "$D.replayed"
cmp "$D.summary" "$D.replayed"
~~~

The API is `study.py::replay(root, pin, evidence, tokenizer, bank=BANK)`. The default evidence bank contains `fast-k32-02` and `k32-02` with their published index, summary, verified report and data files. Use `--bank` for another copy. Keep all pinned [FastK32Check](../ProjectFastK32Check/README.md) and [NaturalState](../ProjectNaturalState/README.md) replay dependencies, the original tokenizer and matching dictionary. Sealed output contains hashes, synthetic predicted IDs and measurements, with no raw prompts, decoded responses, private paths or tensors.
