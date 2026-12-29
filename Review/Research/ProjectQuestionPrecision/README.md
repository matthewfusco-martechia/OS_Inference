# Can the last prompt token use a less distorted copy of the question?

This is a conditional, unassisted K32/V64 diagnostic on **one previously scored logbook**. The same three 32,704-ID inputs, their exact bytes and all requested fields come from [order-01](../ProjectListOrder/README.md). No results are assumed. No input, prediction or stored cache from a previous process is supplied to a new turn.

## Why test this boundary

* [The existing answers](../ProjectLossIsolation/README.md) first disagree on Birch at zero-based prediction 42 between the original and sham orders. They agree on the first six **fields being correct**, their set of answers and their last nine generated IDs. Ten older IDs differ. Original stops at 48, exchange continues and completes all eight. These are associations within one document. Neither the prompt nor prior answer order is independently isolated.
* A forced space after an early stop can reveal a continuation. It cannot undo the already wrong seventh field. Matched and crossed answer histories condition generation on supplied IDs. Those are separate diagnostics. This intervention never reads any of them.
* The fixed reader's `ChunkKVCache.update` restores unquantized BF16 for a chunk attending to itself. The pinned MLXLLM `LLMModel.prepare` reserves one row, evaluates the cache, and returns that last prompt ID. Its separate `nextTokenLogits` then sees all earlier rows through affine4. The [decoder-key](../ProjectEarlyRetrieval/README.md) and [decoder-value](../ProjectTailValues/README.md) probes leave this call untouched. Their first changed attention can only follow prediction 0.

Only at the final **prompt** query, row 32703, replace the affine4 decompressions of the preceding 63 rows with their original BF16 keys and values. Together with the always-BF16 current row this covers the last 64 prompt positions. Those positions include the permuted question IDs 32670, 32676 and 32683. All retrieved records occur earlier. The rule is a fixed suffix length independent of the model's answer, request wording, station names and task. It changes no input ID, affine write routine, token limit, stop rule, decoder, sampling rule, or attention scale. The prompt's last KV row can change downstream of the first affected layer. The first prediction may also change. This is a different arithmetic policy, with no state sharing or claim of stock equivalence.

## What must be observed

The source comparison permits edits only to PromptReader.swift, Oscilla.swift and Command.swift in an isolated build. Reuse the same compiled binary with an explicit `OS_QUESTION_PRECISION` value. All runs execute a single attention on the last prompt query per layer.

| Mode | Copies at the end of the long chunk | Last query sees |
| --- | --- | --- |
| reference | None | Original dequantized history |
| shadow | BF16 K and V | Existing dequantized window copied back via the same scatter path |
| bf16 | BF16 K and V | The captured window in that scatter |

The host reads every BF16 word in the selected K and V slices of the actual MLX operands passed to attention. It evaluates and hashes the output of that same call. The 40 receipts also bind the corresponding pre-scatter windows, captured source, query and current K/V. No second forward or alternate-answer ranking takes place. The candidate must have at least one changed attention output. Through the first such layer, queries, current K/V and all projected prompt KV planes must still agree. Independent 240-plane snapshots compare the first 32,703 rows under a length-32703 domain with the full prompt hash. Ordinary ActiveKV continues to protect the 32,704-row prefill, retained prefix after decode and 32,767 active final rows. Both controls must match all 64 archived IDs, including past stop, and each other's active states. The sham controls must also reproduce the previous two studies' reference state. A source-level operand and output check cannot attest individual GPU instructions.

The only persistent addition across the two prefill calls is 80 contiguous Foundation Data payloads, each 8 × 63 × 128 × 2 = 129,024 bytes. Total **10,321,920 bytes (9.84375 MiB)** plus metadata. In MLX Swift 7ede4fd6, `asData(access: .copy)` evaluates the slice and copies its logical extent into independent storage. No MLX view enters the saved array. Entries are cleared as consumed, with zero held before native decode. Each full 2,043-row K or V plane would instead retain 4,184,064 bytes, or 334,725,120 bytes across both planes and 40 layers. The check holds on even one such positive delta in MLX active bytes versus the matching reference immediately after prepare. This is a conservative anomaly detector. Allocation reuse and unrelated changes can affect that measure.

Peak and total cost require separate observations. Transient index updates, graph evaluation, data copies, the ordinary 1,643,642,880-byte packed allocation, hashing and instrumentation also cost memory. Each triplet separately reports the payload, MLX active bytes before the singleton, MLX active high-water through prefill, process physical footprint high-water and sampled resident estimate. Never add these counters together. The last three must each be under 12 GiB. Sampling can miss peaks. Physical cost of an uninstrumented version remains unknown.

## Qualification and stop

Registration requires two separately sealed, externally pinned sham negatives. First the key study, then the value study linked to it, must each have intact controls and a valid comparison failing the Birch requirement. Missing, incomplete, successful, operationally failed or unrelated parents block this diagnostic. No trial is requested automatically.

Use three fresh processes in reference, shadow, bf16 order per question. Start with sham, then original, then exchange, at most nine launches. Each mode must respect source, private synthetic input, original ten-file checkpoint, offline, queue, power, swap, process and sampling checks from the frozen order collector. A started index cannot be repeated. Stop on the first failed process, missing witness or failed contrast. Seal failures too.

Retain all 64 predictions but count only the frozen unassisted first-stop answer. Report the complete first difference and whether histories still match at 42 and 48. Preserve every official and raw slot, visibility, ordinary stop identity, format, private-ticket isolation, and the separate anywhere-retention check. Require all eight exact on each changed path, recovering Birch and Elm on sham, Elm on original, and protecting exchange. An unchanged failure, a prior-field loss or any less complete answer stops this screen. A change before 42 precludes isolating a correction at 42. No result can authorize unseen evaluation, deployment or speed claims. A failure rejects this particular prompt boundary intervention, leaving document-wide precision and generated history open.

## CPU checks

Python 3.10+ and the existing pinned scripts and archived order and K32 metadata suffice. The default suite uses synthetic process records and temporary files in this folder. The optional private source comparison only regenerates files in memory from the existing selective K32 source tree.

~~~sh
R=Research/ProjectQuestionPrecision
S=../project-quality2/.build/project/select-k32
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --parent "$S" -v
python3 -I -B -S "$R/stage.py" --parent "$S"
~~~

The last command must print `29153246a3ed16c1ee862deb0350580e170fa0dec35b134d3b454257f9196618`. It verifies the original 82da699b… selective stage and c29426cc… order overlay. These CPU tests do not compile Swift or validate hardware execution.

## Conditional queue-owner commands

Only after both reviewed negative parents and separate authorization, choose an empty destination name B under .build, new working folder D and new export OUT. Point XCODE at the original order-01 local dependencies and Release objects, PY at the isolated Python with tokenizers 0.22.2, and OSCILLA_MODEL_DIR at the original 128K checkpoint. Use the existing AC lock with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. The collector supplies the mode to each fresh child. KD and VD identify the sealed **data** directories. KP and VP are the respective plan hashes and KH and VH their evidence digests.

~~~sh
python3 -I -B -S "$R/stage.py" --parent "$S" --out "$B"
bash "$B/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --parent "$S" --out "$B" --check
T="$OSCILLA_MODEL_DIR/tokenizer.json"
parents=(--keys "$KD" "$KP" "$KH" --values "$VD" "$VP" "$VH")
"$PY" -I -B "$R/study.py" init "$D" "${parents[@]}" --tokenizer "$T" --cli "$B/oscilla"
~~~

Record the returned PIN externally before any launch. Issue only the next supervised index I, starting with 0 and ending no later than 8. A failure returns nonzero and prohibits further launches.

~~~sh
"$PY" -I -B "$R/study.py" run "$D" "${parents[@]}" --pin "$PIN" --cli "$B/oscilla" --index "$I"
"$PY" -I -B "$R/study.py" replay "$D" "${parents[@]}" --pin "$PIN" --tokenizer "$T" --partial
"$PY" -I -B "$R/study.py" seal "$D" "${parents[@]}" --pin "$PIN" --tokenizer "$T" --out "$OUT"
~~~

Seal preserves a failed series and returns nonzero after printing its report. Keep the returned evidence_sha256 externally as SHA. Portable replay requires this folder, ProjectTailValues and its pinned transitive dependencies, the archived order and K32 data, both parent exports and the same tokenizer. No weights, source checkout of the staged engine, executable or hardware are required for replay.

~~~sh
"$PY" -I -B "$R/study.py" replay "$OUT" "${parents[@]}" --pin "$PIN" --tokenizer "$T" --evidence "$SHA"
~~~

The API is `Study(tokenizer, (KD,KP,KH), (VD,VP,VH)).replay(Path(OUT), PIN, SHA)` from study.py. The full unassisted trajectories stay in separate per-case results. No raw prompt IDs, decoded text, model data or sidecar contents are exported.
