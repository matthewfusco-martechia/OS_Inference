# One free digit on the original 32K logbook

This diagnostic is limited to **one already scored question**. The [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/verified.json) and [groups-comparison](../../docs/prefill/project-cycle/evidence/groups-comparison/verified.json) archives give the following unassisted answers.

| Runs off / on | Profile | Proposal at 43 | Field seven | First stop index | Elm | Strict |
|---|---|---|---|---:|---|---|
| 0 / 1 | k32 = K32/V64 | 8, ID 23 | Birch | 48 | Absent | Fail, 7/8 |
| 2 / 3 | g32 = K32/V32 | 4, ID 19 | Cedar again | 55 | Correct | Fail, 7/8 |

The first 43 output IDs agree, including the leading 2 in field seven. The second digit is the earliest split. **Neither observed profile preserved Birch and returned Elm.** The score comparison asks how close the two actual proposals were at the last common free history. An Elm result at index 49 or later under G32 follows an incorrect field seven. There is no observation of what G32 would have done after a correct Birch. No history, alternative, rank or label is fed back to the decoder.

## Reading a complete result

Inspect contrast and cases[1].decision and cases[3].decision in the replay. Positive birch_minus_cedar.raw favors Birch's digit. Compare it to winner_minus_runner_up over the whole vocabulary. Scores are the native BF16 logits before greedy reduction. The steps field counts representable BF16 steps with signed zeros collapsed. Lowest ID wins ties. The fixed hypothesis of a tie or adjacent representations **on both sides** fails if either absolute gap exceeds one step. A mixed result identifies which profile was close. No margin implies an achievable fix or a calibrated probability.

Each profile uses its own archived implementation, including different MLX cache update paths and packed kernels. Equal input and output prefixes do not establish equal internal states or isolate V quantization alone. The original scores remain unchanged. No timing, unseen, deployment or recovery credit is available. Four fresh processes repeat one question.

## Checks and source

MLX emits ID 0. Native step 42 consumes token 42 at position 32,746, reads ring slot 0 and writes slot 1. In on mode one blit in the original command after argmax copies 151,936 BF16 words and seven witness words into a 311,296-byte allocation. The observer checks every score and the feedback word. Only the thirteen registered alternatives, ranking evidence, aggregate outside maximum and payload hash leave the score observer. Replay independently checks ranks, tie rules and the position, input, result and feedback against the actual IDs. It cannot reconstruct a discarded GPU vector.

Both processes must reproduce all 64 archived greedy predictions per profile. Only pre-stop text counts, using the original scorer. Post-stop work audits identity. The observer-off and observer-on processes must agree on 240 logical planes at 32,704 and 32,767 active rows and on a prompt-prefix recheck after decoding. K32 must also match the earlier [choice-01](../../docs/prefill/project-cycle2/evidence/choice-01/verified.json) planes. No historical G32 planes are available. Cross-width digests are never compared.

From the research root, the first check uses synthetic receipts and published answers. The optional second check composes sources in memory from local immutable f00d709 blobs, with fetching disabled.

~~~sh
R=Research/ProjectDigitChoice
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --check-source -v
~~~

## Coordinator-only pilot

The first local assembly used a different Release tree. The dependency gate found 19 mismatches among 20 objects and rejected that assembly before any model launch. A new build used the registered Release inputs for both widths. Keep the registration check even when a generated source digest matches.

The overlay requires the pinned ProjectSelective and ProjectG32Host/G32Metal generators and [ChoiceMargin](../ProjectChoiceMargin/README.md) observer sources. XCODE must supply the same twenty Release objects as both original studies. Select new directories. Verify the printed stage hashes before building.

~~~sh
B="$PWD/.build/second/digit-choice-build-01"
D="$PWD/.build/second/digit-choice-01"
OUT="$PWD/.build/second/digit-choice-01-sealed"
PY=../inkling-native/.build-inkling/m5-backends-01/pbench/backend/venv/bin/python
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S "$R/stage.py" k32 --out "$B/k32"
python3 -I -B -S "$R/stage.py" g32 --out "$B/g32"
~~~

| Profile | Required stage SHA-256 |
|---|---|
| k32 | 19592036f9375a5c729a0bc6e7ea58594d1458891edea1bf52c939c7ffb54c18 |
| g32 | f50db1945d51514e516decbc66c870db7256e91e344da09fd6edffc95d1a5095 |

~~~sh
bash "$B/k32/build.sh" "$XCODE"
bash "$B/g32/build.sh" "$XCODE"
"$PY" -I -B "$R/study.py" init "$D" --tokenizer "$T" --k32 "$B/k32/oscilla" --g32 "$B/g32/oscilla"
~~~

Record the printed plan SHA externally as PIN. Only the coordinator may run the next single index I under the existing exclusive AC supervisor with OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER set to 1 and the registered 128K model. Use I = 0, 1, 2, 3 in order. Each started attempt is spent. The runner sets OS_CHOICE_MARGIN internally. Reject any drift, resource failure or incomplete receipt. The inherited guards include ten checkpoint hashes, linked objects, GPU busy at most 15%, AC, no swap-outs, 360 seconds per process, at least two samples with gaps at most 1.5 seconds, confirmed exit misses only and sampled, resident, footprint and reported prefill peaks below 12 GiB.

~~~sh
"$PY" -I -B "$R/study.py" run "$D" --pin "$PIN" --index "$I" --k32 "$B/k32/oscilla" --g32 "$B/g32/oscilla"
"$PY" -I -B "$R/study.py" replay "$D" --tokenizer "$T" --pin "$PIN" --partial
"$PY" -I -B "$R/study.py" seal "$D" --tokenizer "$T" --pin "$PIN" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" --tokenizer "$T" --pin "$PIN" --evidence "$SHA"
~~~

Seal only a completed or terminally failed series. Failed series retain a nonzero exit. Independently pin evidence_sha256 as SHA. The Python entry point is runpy.run_path on study.py followed by Study(tokenizer_path).replay(data_path, pin, evidence) with pathlib paths. Preserve this directory, ProjectFieldStability and ProjectPrecisionCrossover readers, ChoiceMargin and its portable dependencies, and the complete public groups-comparison, k32-02, order-01 and choice-01 packages. Replay uses the pinned tokenizer to reconstruct one original question and verify redacted process bytes. It needs no executable, raw prompt file, weights or source checkout history.
