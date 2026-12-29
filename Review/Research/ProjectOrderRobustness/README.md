# Does one fixed attention scale improve answer order?

This is a numerical experiment on the existing K32/V64 reader. It has **no measured result**. A pass would justify independent testing on already reviewed tasks. All release, timing and unseen-input gates stay closed.

On three orders of one document, [the free K32 controls](../../docs/prefill/project-cycle2/evidence/order-01/verified.json) scored 6, 7 and 8 of 8 positions. [ChoiceMargin](../ProjectChoiceMargin/README.md) showed two different errors. On the sham order Elm's first digit led Birch's by 4.50 logit units at index 42. In the original order stopping led a space by 3.375 after 48 correct predictions. Changing the stop alone leaves the first error. [NativeRange](../ProjectNativeRange/README.md) changed both positions and gain with G64. The current-row, history and coefficient probes vary cache operands. None of those contrasts isolates the native query scale at unchanged prefill.

## One fixed change

The pinned decoder applies the 4× YaRN magnitude gain to queries and keys before rotation. The FP32 gain 1 + 0.1 ln(4) has bits 0x3f91be9c. Its nearest-even BF16 value is 1.140625. The experimental path divides the native query multiplier by the **square** of that rounded value. The stock and scaled FP32 parameter bits are 0x3db504f3 and 0x3d8b22ca. This approximates removing the nominal two-sided gain from the attention scores. Rotations, earlier rounding, cache compression and the prompt's hidden states remain.

This scales attention inside the network. Greedy output selection and feedback remain unchanged. For fixed finite scores a positive factor preserves rank and reduces the relative weight of the largest term against any smaller term. A previously underweighted key may matter more. A correct key may also lose weight. The toy test checks both effects. It supplies no evidence about which occurs here. No gain sweep, per-answer switch, correction, injected history or retry is authorized.

One fresh binary supports both selectors. Every process runs the same MLX prompt computation through ID 0. All 40 layers at each of 63 native steps use the selected scale. The shipped Metal shader bytes, K/V writes, attention partitioning and final argmax code are unchanged. A same-command blit after compute records the position, count, free-feedback sentinel, ring cursor, bound scale, gain, partition count, consumed token, predicted token and next input at **every** step. This checks the bound parameter and feedback. It does not observe per-head attention, prove which source records received weight or isolate a head. The ordinal stays global across the answer and the forced audit suffix.

## Registered order and stop rules

| Jobs, stock then scaled | Already scored question | Required stock outcome | Required candidate outcome |
|---|---|---|---|
| 0, 1 | Cedar and Oak swapped | 6/8, stop 48 | Preserve 0–41, first change at 42, restore Birch and Elm |
| 2, 3 | Second dictionary, K32-02 job 06 | 8/8, stop 55 | Preserve all IDs through stop |
| 4, 5 | Original logbook | 7/8, stop 48 | Preserve 0–47, first change at 48, restore Elm |
| 6, 7 | Cedar and Elm swapped | 8/8, stop 55 | Preserve all IDs through stop |

These are four questions on two documents. The historical key held_out_dictionary belongs to the published second dictionary. The stage accepts only those four public prompt digests. The original grader uses the visible prefix before the first ordinary stop. Each candidate needs exact formatting and all eight fields with the same stop ID at index 55. A lost original position, literal slot or code presence is a hold. All processes retain 64 greedy predictions including the forced suffix. There is no independent natural-stop timing observation.

Each stock run must reproduce all 64 archived IDs. The three logbook controls must match their previously observed K32 prompt and final cache roots. The historical dictionary has only an ID anchor. In every pair all 240 newly measured prompt planes, the unchanged first prediction and the native partitioning must match. Both arms recheck the original prompt prefix after decode. Later-layer state must change. When both trajectories feed back all the same 63 IDs, layer zero must still agree. The first failed control, measurement, state check, or scored negative stops the series. Preserve that attempt and all preceding records. No unattempted question receives credit.

The allocation is 1,643,642,880 bytes of KV plus 16,384 bytes of observer storage. Adding a nominal 2,560-row chat reserve to KV would charge 1,686.25 MiB. These are fresh runs without chat or sharing. Actual sampled, process and reported prefill peaks must each be below 12 GiB. Sampling can miss transients. Stock always runs first. Neither instrumentation nor this fixed order supports a timing conclusion.

## CPU checks

From the project root, the default suite uses only Python, the pinned parent scripts, test fixtures and public evidence. The optional source check reads the eleven pinned files from the original checkout and validates composition and all 20 Release object positions with synthetic receipts. It does no compilation.

~~~sh
R=Research/ProjectOrderRobustness
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --source ../qwen-prefill -v
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill
~~~

The dry stage hash must be 3348a67f7d3383cc2f6bc8d9b082c47c6970f8be94d85906d4d3341ac3238567. Keep these files together with the public LayerHistory, RecoveryCriteria, ListOrder, ActiveKV, ChoiceMargin and FitTrial fixture dependencies and their pinned scripts and public controls.

## Coordinator only

Use three new private paths SLOT, D and OUT. SLOT must be an absolute path under .build. Use the original **project-release** products. PY is the existing offline interpreter with tokenizers, T the registered tokenizer.json. Registration and replay also require the matching system dictionary at /usr/share/dict/web2. The collector binds the order-01 and K32-02 registrations and evidence, public control roots, complete observed IDs by digest, executable, generated source files, parent object receipt and per-question jobs.

~~~sh
umask 077
R=Research/ProjectOrderRobustness
XCODE=../project-release/Apps/BaselineBench/.build/xcode
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$SLOT"
bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$SLOT" --check
"$PY" -I -B "$R/study.py" init "$D" --tokenizer "$T" --cli "$SLOT/oscilla"
~~~

Run the build and each physical job under the existing exclusive coordinator lock. Record the printed PIN externally before any measurement. Each measured launch requires OS_CORE_QUEUE=1, OS_LOCAL_M5_QUEUE=1, OS_REQUIRE_POWER=1 and OSCILLA_MODEL_DIR pointing to the approved 128K profile. The collector alone sets OS_ORDER_SCALE to stock or scaled. Keep original ten-file identity, AC power, zero swap-outs, GPU preflight at most 15%, more than 10 GiB free, a 360-second limit, at least two samples, maximum gap 1.5 s and a confirmed exit-only exception for a missed sample. Choose one I from 0 to 7 in the registered order. Review each receipt before another launch.

~~~sh
"$PY" -I -B "$R/study.py" run "$D" --pin "$PIN" --index "$I" --cli "$SLOT/oscilla"
"$PY" -I -B "$R/study.py" replay "$D" --pin "$PIN" --tokenizer "$T" --partial
~~~

Seal a complete or terminal series once. Record evidence_sha256 externally as SHA. A negative or invalid series returns a nonzero status while retaining the report. The export omits raw input and decoded text. The plan and file digests must be held independently by the coordinator.

~~~sh
"$PY" -I -B "$R/study.py" seal "$D" --pin "$PIN" --tokenizer "$T" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" --pin "$PIN" --tokenizer "$T" --evidence "$SHA"
~~~

For executable-free review, load study.py using runpy and call Study(Path(tokenizer)).replay(Path(data), pin, evidence). Read status, pairs, first_failure, cases and pending. Status can be partial, invalid, resource_hold, scored_negative or screen_complete. Passing a small seen panel grants no release, timing or generalization credit.
