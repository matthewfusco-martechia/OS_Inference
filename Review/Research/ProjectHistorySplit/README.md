# Does either earlier-chunk operand reproduce the dictionary error?

The failed [LayerHistory](../ProjectLayerHistory/README.md) sentinel is the prerequisite. On the previously scored second dictionary, original K32/V64 and rounded layer-major traversal both returned all eight fields. Joint BF16 history first substituted Elm for Maple, repeated Elm and ended with Maple in Birch’s slot. It retained six positions, seven codes anywhere and the ordinary stop at index 55. The original failure still blocks its remaining nine jobs.

Both hypotheses use that one question. One registration freezes **two independent three-process plans** before either starts. Each gets its own controls, chain, export and stopping rule. One executable accepts only the dictionary file hash. All six attempts use fresh processes, unchanged 4-bit K32/V64 cache writes, the same prompt, greedy decoding and the original budget of 64 predictions.

| Ordinal | Key plan | Value plan |
|---|---|---|
| 0 | Original traversal | Original traversal |
| 1 | Rounded layer-major K and V | Rounded layer-major K and V |
| 2 | Earlier K at BF16, earlier V rounded | Earlier K rounded, earlier V at BF16 |

At each of the 585 historical attention calls the selected operand must change and the other must match that layer's ordinary rounded input. Calls consume current rows at BF16 in every mode. Later layers may see changed hidden states. The final singleton input, native decode and stop rule stay fixed. Both raw tensors remain available for the witnesses. The conservative layer-major KV charge is 2,403,991,552 bytes including reserve and workspace, under 2,560 MiB. It does not bound all allocator transients. Sampled resident, footprint, resident snapshot and MLX peaks must each stay below 12 GiB.

## Interpretation

Each original and rounded control must reproduce its predecessor's 64 IDs and all 240 active planes at both prefill and forced decode end. The first changed attention call must match the predecessor inputs, show the stipulated operand selection and change its output. All 15 layer-zero changed-word counts for that operand must match the joint run. Each changed run must preserve layer-zero prompt planes and change deeper state.

* **Exact retention** requires all eight positions, exact visible text under the original scorer and the same 56 IDs through the stop. Later differences remain visible separately.
* **Same first substitution** requires the entire first Elm code and a delimiter or ordinary stop. The first digit alone is insufficient. Whole-answer agreement with the joint failure is separate.
* **Different regression** records any other scored loss, including a changed stop. The inherited failure code `incomplete_or_changed_format` covers any inexact answer. Check `format_ok` separately.
* **Pending or unverified** carries no attribution. Keep the first failure and unused suffix. Integrity violations reject replay.

If a single change reproduces the first substitution, it sufficed on this path. If both retain the answer, only the joint run failed among these measured settings. Later errors can follow earlier substitutions. There is no order test on the logbook, evidence for other documents, timing decision, automatic selection or promotion here.

## Offline checks

From the repository root use the sibling source only for the optional in-memory reconstruction. The first command needs only the published scripts and ordinary synthetic controls.

```sh
R=Research/ProjectHistorySplit
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --source ../qwen-prefill -v
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill
```

Expected stage SHA-256 is `bf491b5b06f858fac4635b3d5876304b9939817d9e170b61b1fe6ea51a443919`. The verified inputs are the original LayerHistory source stage, the same 20 Release objects from project-release, the K32-02 and order-01 evidence, and the sealed failed parent. PY and TOKENIZER denote the original Python environment and tokenizer. Registration and evidence replay require the matching system dictionary and tokenizer. Replay requires no compiled executable or weights.

## Coordinator only

Set LH to the sealed LayerHistory data directory. Use new absolute private S, WORK and separate OUT paths. S must be under a private .build tree. Keep the approved device lock for compilation and every individual run.

```sh
umask 077
LP=d304b7ebb443cc41198d1790ecd000aab96e77204116612e03ab910a5e9e20da
LE=8599ba8dfb580d931c1ffc7242cc494e5748f61cb0d137a0b5a20977c5b0b07b
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$S"
bash "$LOCK" bash "$S/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$S" --check
"$PY" -I -B "$R/study.py" init "$WORK" --parent "$LH" "$LP" "$LE" --cli "$S/oscilla" --tokenizer "$TOKENIZER"
```

Record both printed pins externally. Set SIDE to key first, then value, and PIN to that side’s pin. Keep both original plan files. Every invocation verifies its parent. The existing queue supervisor supplies the pinned model, OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER. Leave OS_LAYER_HISTORY unset. Run exactly one I at a time, 0 then 1 then 2. Preserve all spent attempts, including interruptions. Stop that side immediately on any failure. A scored negative does not choose or cancel the other hypothesis. Hold all device work for operator review on safety or integrity failures.

```sh
bash "$LOCK" "$PY" -I -B "$R/study.py" run "$WORK/$SIDE" --parent "$LH" "$LP" "$LE" --cli "$S/oscilla" --side "$SIDE" --pin "$PIN" --index "$I"
"$PY" -I -B "$R/study.py" replay "$WORK/$SIDE" --parent "$LH" "$LP" "$LE" --tokenizer "$TOKENIZER" --side "$SIDE" --pin "$PIN" --partial
"$PY" -I -B "$R/study.py" seal "$WORK/$SIDE" --parent "$LH" "$LP" "$LE" --tokenizer "$TOKENIZER" --side "$SIDE" --pin "$PIN" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" --parent "$LH" "$LP" "$LE" --tokenizer "$TOKENIZER" --side "$SIDE" --pin "$PIN" --evidence "$STAMP"
```

Seal each complete or terminal side once. Record its evidence_sha256 as STAMP. A scored failure prints the report and exits 1 even on seal and replay. Compare the two verified outputs with the following command. It reports both decisions regardless of success.

```sh
"$PY" -I -B "$R/study.py" compare --parent "$LH" "$LP" "$LE" --tokenizer "$TOKENIZER" --key "$KEY_OUT" "$KEY_PIN" "$KEY_STAMP" --value "$VALUE_OUT" "$VALUE_PIN" "$VALUE_STAMP"
```

The adapter is `Study(tokenizer, (data, pin, evidence), side).replay(folder, side_pin, side_evidence)` in study.py. Use paths for tokenizer and folder. Pass only the two freshly replayed reports to `review.py` via `paired(key, value)`. The reports include both plan pins, the frozen negative parent, each attempt and any pending indices.
