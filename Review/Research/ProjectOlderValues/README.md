# Older prompt values during K32 decode

This conditional study asks whether the reader can recover both missing positions on the **one previously scored sham order** by changing only the values read from older prompt rows during native decode. The frozen K32/V64 answer puts Elm in Birch’s seventh slot at output index 42, then stops at 48. A continuation alone leaves the seventh position wrong. No inference or quality result is implied by a successful source check.

## Eligibility

Dry composition and synthetic tests need no physical evidence. Writing a build stage, checking it and every subsequent study action require fresh replays of three external seals.

1. The published [early-02](../../docs/prefill/project-cycle2/evidence/early-02/index.json) final-key and [tailv-01](../../docs/prefill/project-cycle2/evidence/tailv-01/index.json) final-value attempts must match both pinned plans and evidence digests.
2. The separate [older-key](../ProjectOlderKeys/README.md) experiment must have a sealed reference, shadow and BF16 candidate. The ordinary controls must be intact and the candidate must demonstrate a real downstream effect on the 32,746-row cut at fixed consumed history. ID indices 0–41 must equal the original stream. A gain, loss of a previously correct field, earlier drift, missing effect, partial run or operational failure blocks the value experiment.
3. The only qualifying older-key outcome retains six correct positions and fails to recover Birch. Its recorded quality holds must be exactly `birch_not_recovered`, `no_positional_gain` and `missing_full_recovery`. If the first difference comes later than 42 or is absent, the parent also records `wrong_first_divergence`. This remains a failure of the original objective. That one extra hold is permitted when evaluating this specific negative. All other state and resource holds block admission.

The older-key seal stays a failed study with all its codes. The child records its parent plan, evidence, executable, state and operand commitments along with the first difference. It requires a separate executable and later process clocks. No automatic launch or retry occurs.

## Fixed contrast and checks

Use one serial build, three fresh single-use processes, one each in the following order. The only authorized prompt digest is the 32,704-ID order-01 sham question at job 05. Generation receives no target answer or supplied history. The original scorer consumes only predictions before the first ordinary stop. All 64 predictions, clock callbacks and the forced audit suffix remain part of the evidence.

| Index | Mode | Requirement |
| --- | --- | --- |
| 0 | reference | The standard reader reproduces all original IDs and all prefill, cut and final plane commitments. |
| 1 | shadow | Capture and sample V but consume the original packed operands. Match the reference IDs and active states. |
| 2 | bf16 | Read the original pre-pack V during native decode. Require matching shadow inputs and identical prefill, plus measured operand differences. |

The overlay derives from the exact older-key stage. It leaves ordinary cache writes, K reads, prefill attention, the final 64 prompt rows, generated rows, all other layers, decode cursor and fallback path intact. The six zero-based layers are 3, 10, 16, 23, 30 and 36. The retained interval is [0, 32640) across all eight KV heads. Every selected value outside that interval uses ordinary V64 unpacking. The ordinary Metal kernel remains byte-identical.

For 63 steps the instrumented shader reports 1,024 probes per selected layer. It records the offset and selector, captured BF16 word, packed reconstruction and actual component of the value vector used by `val * weight`. The host independently checks the source and recomputes each V from logical planes 3–5 with two coefficient groups per row. Every layer and step needs at least one real operand difference. Input and sidecar digests must agree between shadow and BF16 while the tagged sample digests differ. Earlier key witnesses cannot substitute. The 387,072 samples do not prove every hardware operation.

Credit requires matching IDs 0–41, first divergence at 42, both Birch and Elm restored, eight correct plain fields and ordinary stop at 55. The cut rehashes a prefix of the final active cache. The first 24 planes must be unchanged and at least one later plane must differ at the cut and in the final snapshot. A repaired digit changes later history, so the stop at 48 would no longer be an independent matched decision. Even a pass permits only separate review on this document. It provides no speed, release, confirmation or shared-service qualification.

The inherited allowance totals 2,489.03125 MiB against 2,560 MiB including packed capacity, 2,560 reserved chat rows, a 382.5 MiB sidecar, 5.90625 MiB of witnesses and the [temporary and allocator allowances](../ProjectOlderKeys/README.md). The two mapped extents are page aligned and held through the synchronous decode drain. The capture performs 96 copies. The source region normally occupies 107.578125 MiB of packed V. A single traversal per step would add about 16.91 GiB of logical reads across 63 steps. This estimate excludes witness work and cannot predict physical traffic or latency. Separately require every observed process, resident, footprint and MLX peak below 12 GiB. Keep the existing active-rise, polling, power, storage and swap checks.

## CPU checks

From the repository root with Python 3.11 or newer, use the published helpers including the pinned older-key tests, order-01 and choice-01. The first command runs seven portable tests and skips source composition. The second runs all eight against the pinned original sibling files. The third returns only the stage digest. No test requires model or tokenizer files.

~~~sh
R=Research/ProjectOlderValues
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --source ../qwen-prefill -v
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill
~~~

Expected stage SHA-256 is `20254fc8c47df66182859d6e630a56911f162d333483b6dade9ce156090e38c6`.

## Coordinator only

After independent review, set OD, OP and OH to the external older-key data folder, plan SHA-256 and evidence SHA-256. Use a new private B directory under .build and new independent data and export directories D and OUT. Use the same pinned project-release Release objects, offline Python with tokenizers 0.22.2, and the approved tokenizer path TOK. Keep the exclusive AC queue and OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER at 1 for supervised device work. Only physical collection uses OSCILLA_MODEL_DIR.

~~~sh
R=Research/ProjectOlderValues
EV=docs/prefill/project-cycle2/evidence
KP=06a809da452779c3ffbb7f5fadbcc38b0ac86d25580d8f93f5b2c50b28690855
KH=8d4d6c654c708949282d1c01d75f866c804abeb15457ef2d8a85f0a5c0f07fca
VP=29478c6bef2060f68c49844a74263d247f04156e0d995237bc7f2bed3f688fdd
VH=c8bd067ba87a200cc781b6120c8af718a12e38397b6aded758cfeeb3392989d2
parents=(--tokenizer "$TOK" --keys "$EV/early-02/data" "$KP" "$KH"
         --values "$EV/tailv-01/data" "$VP" "$VH" --older "$OD" "$OP" "$OH")
"$PY" -I -B "$R/stage.py" --source ../qwen-prefill --out "$B" "${parents[@]}"
bash "$B/build.sh" ../project-release/Apps/BaselineBench/.build/xcode
"$PY" -I -B "$R/stage.py" --source ../qwen-prefill --out "$B" --check "${parents[@]}"
"$PY" -I -B "$R/study.py" init "$D" "${parents[@]}" --cli "$B/oscilla"
~~~

Record the printed PIN externally before execution. Invoke one index I at a time, starting at 0, and review the result before advancing. Every attempted index is spent, including failed jobs. A failed or interrupted attempt ends the chain. Seal only a completed triplet or a terminal failure and record the returned evidence_sha256 independently as SHA.

~~~sh
"$PY" -I -B "$R/study.py" run "$D" "${parents[@]}" --cli "$B/oscilla" --pin "$PIN" --index "$I"
"$PY" -I -B "$R/study.py" replay "$D" "${parents[@]}" --pin "$PIN" --partial
"$PY" -I -B "$R/study.py" seal "$D" "${parents[@]}" --pin "$PIN" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" "${parents[@]}" --pin "$PIN" --evidence "$SHA"
~~~

The callable API is `Study(tokenizer, keys, values, older).replay(folder, pin, evidence)`. Each parent is a (data, pin, evidence) tuple. Use Path objects for the tokenizer and folder. Replay needs the frozen helper sources, public K32 and order evidence, compatible tokenizer and the three sealed parents. It needs no native executable or private build. An unsuccessful result exits nonzero even when its seal has been exported. Read the original failures alongside the additional disposition.
