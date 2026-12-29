# Do the last prompt values change the wrong digit?

This is a separate candidate on one previously scored 32,704-ID logbook. **No key-only outcome is assumed.** The commands that register, run and replay this study require a sealed [key-only study](../ProjectEarlyRetrievalCheck/README.md) with a valid negative first triplet. No candidate has authorization for independent confirmation or release.

The identical original question in the earlier [G32 study](../../docs/prefill/project-cycle/evidence/groups-comparison/verified.json) and [K32 study](../../docs/prefill/project-cycle2/evidence/k32-02/verified.json) scored 7/8 both times. The raw predictions in jobs 04 and 12 agree through index 42. G32 repeats Cedar in Birch's slot, then emits Elm and stops at 55. K32 gets Birch but stops at 48. The earlier full BF16 cache gave both codes. The earlier arithmetic changes also affected prefill. They do not identify which values or layers mattered.

This test keeps all 4-bit cache writes, the K32 decoder keys, V64 outside the window and all prefill attention unchanged. It takes a separate BF16 copy of the **values** at prompt positions 32640 through 32703, including the separately evaluated logits row. All source records precede that window. The changed path substitutes them for the unpacked values only at those positions during the 63 native steps. It never supplies answer digits, changes stopping, uses stored history or reads an example chosen by a model response.

## Evidence required

* Replay all key-only parent files under externally recorded plan and evidence digests. Require exactly reference, shadow and bf16 for sham. Both controls must have passed. The third process must have valid matching controls and a checked candidate state, with failures solely from the frozen quality checks and including birch_not_recovered. A pending, incomplete, successful or operationally failed parent blocks registration. The plan and executable for the value study are distinct.
* Only OS_TAIL_VALUES controls this binary. The host rejects OS_EARLY_KEYS. Reference uses ordinary K32/V64. Shadow captures the BF16 values and samples them in Metal while using the usual V64 values. The bf16 arm samples the substituted value used by the accumulator. Value tags 0xb610 and 0xb611 distinguish these two routes. The host checks 1,290,240 visits, normalizes the tags and compares every sampled word against the separate 5 MiB buffer. The checker requires schema 2 and plane value before passing the geometry and active-state evidence to the original checks.
* On sham, both fresh controls must also reproduce the key study's reference prefill and final active digests. Reject repeated key sidecar or witness hashes. The value candidate must agree with its own controls on initial ID, prefill state, full sidecar and normalized samples. The independent key and value screens share a direct comparison only on sham. The other layouts use their respective archived K32 controls.
* Repeat the original three-process order per question. Stop immediately if the first triplet fails to recover Birch in slot seven, the second lacks a real gain on original, or the third loses the exact exchange. Preserve all existing positional, raw, strict, format, stop, visibility, privacy and resource requirements. Lost presence anywhere is a separate retention hold. The original scorer never counts post-stop digits. No gains can be pooled across key and value candidates or question orders.

The earliest divergence determines whether proposal 42 is comparable under the same generated history. Even a win cannot isolate all key versus value effects. Full-history precision, prefill, generated rows and interactions remain untested. No speed or process-memory equivalence follows from the instrumented paths.

## CPU and source checks

From the research root, the first test uses synthetic event records and the existing public order-01 anchors. The optional source check regenerates the two source trees **in memory**. No builds or registrations occur.

~~~sh
R=Research/ProjectTailValues
S=../project-quality2/.build/project/select-k32
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --parent "$S" -v
python3 -I -B -S "$R/stage.py" --parent "$S"
~~~

The dry stage digest must be 1541075b756bed8505c9c991a50b67083d327a85b441180346637cf6f53a9dfe. The composer first recreates the key stage f0dc7a74… and verifies its source identity. Only the queue owner can build the new private overlay under the same Release dependencies. Use a fresh absolute B below .build, a fresh D and OUT, the existing PY with tokenizers 0.22.2, and the original Qwen3-14B-4bit-128K model directory.

## Deferred coordinator commands

Only after the reviewed key-only negative is sealed and separate execution authorized, set KD to the sealed key-only data folder, KP and KH to its externally retained plan and evidence hashes. Run inside the existing exclusive AC queue with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. Use separate plan and evidence pins for values. All source, object, model, host and resource checks remain in force.

~~~sh
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S "$R/stage.py" --parent "$S" --out "$B"
bash "$B/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --parent "$S" --out "$B" --check
"$PY" -I -B "$R/study.py" init "$D" --keys "$KD" "$KP" "$KH" --tokenizer "$T" --cli "$B/oscilla"
~~~

Record PIN externally before any launch. Each call uses an isolated process. Never retry a started index or continue after an error. Indices 0–2 are sham, 3–5 original and 6–8 exchange.

~~~sh
for I in 0 1 2 3 4 5 6 7 8; do
    "$PY" -I -B "$R/study.py" run "$D" --pin "$PIN" --keys "$KD" "$KP" "$KH" --cli "$B/oscilla" --index "$I" || break
done
"$PY" -I -B "$R/study.py" replay "$D" --pin "$PIN" --keys "$KD" "$KP" "$KH" --tokenizer "$T" --partial
"$PY" -I -B "$R/study.py" seal "$D" --pin "$PIN" --keys "$KD" "$KP" "$KH" --tokenizer "$T" --out "$OUT"
~~~

Seal can preserve a failed series and will exit 1 after reporting it. Retain evidence_sha256 independently as SHA. Portable replay needs this directory, the frozen key composer and helper template, key collector, order and K32 public dependencies listed in the key README, both sealed data folders, and the same tokenizer. No binary or model weights are used in replay.

~~~sh
"$PY" -I -B "$R/study.py" replay "$OUT" --pin "$PIN" --keys "$KD" "$KP" "$KH" --tokenizer "$T" --evidence "$SHA"
~~~

The Python API is Study(tokenizer_path, (KD, KP, KH)).replay(out_path, PIN, SHA) from study.py. The result links parent_pin and parent_evidence to keys, and order_pin and order_evidence to order-01. sham_comparable means both sham trajectories are valid for comparison even if the value result also fails. independently_qualified, timing_eligible, eligible_for_unseen and release_qualified all remain false.
