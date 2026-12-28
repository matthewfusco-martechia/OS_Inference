# Does the omission follow the last requested station?

This diagnostic uses **one previously seen 32,704-ID maintenance log** from [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/verified.json). Under the original question, G64 starts a labelled reply and uses all 64 predictions partway through the sixth code. K32/V64 prints seven correct codes and stops after 48 predictions. Both leave Elm unanswered. Neither reaches a digit for the eighth request. This observation alone cannot tell whether Elm's value would be retrievable earlier in the answer.

## Frozen intervention

All three questions preserve every record, source offset, answer format instruction, punctuation mark, chunk boundary and the overall ID count. Only two single-ID name tokens in the *question* move in each edited version. The source positions are 1,001, 5,243, 9,809, 14,050, 18,617, 22,858, 27,424 and 31,665. Offsets below are zero-based. Reply slots are one-based.

| Index | Question | Requested slots 2, 5, 8 | Input IDs changed at | Arm order |
|---|---|---|---|---|
| 0, 1 | Original | Cedar, Oak, Elm | None | G64, K32 |
| 2, 3 | Exchange | Elm, Oak, Cedar | 32670, 32683 | K32, G64 |
| 4, 5 | Sham | Oak, Cedar, Elm | 32670, 32676 | G64, K32 |

Each command starts a new process without reuse and forces 64 predictions. No predicted or expected answer is inserted into a prompt. Both original replies must reproduce all 64 earlier IDs, including any post-stop suffix, before the exchange. The sham tests whether rearranging the two earlier, previously correct names perturbs the same reply without moving Elm.

## Interpretation fixed before collection

Compare the three replies **within each profile**. Preserve the original [positional score and whole-answer rule](../../scripts/long_context.py). Also inspect all numeric slots, including malformed runs, and each requested code's presence anywhere through the first stop. Presence confers no additional credit. The attempt diagnostic accepts plain runs or a prefix of correctly ordered station labels, ignoring case for labels only. Unexpected prose, reordered labels or ambiguous structure leave the attempt unresolved. A label alone does not establish an attempted digit. The unmodified scorer still grades such a response.

Require a stable overall syntax and identical decoded text through the first digit run. Require correct early Cedar and Oak in both original and sham and correct Oak in the exchange. Require unchanged slot assessments outside the three manipulated labels. For the following patterns Elm must be absent in slot eight in both original and sham.

* Correct Elm early and absent terminal Cedar is consistent with the late omission following list order.
* Incorrect or malformed early Elm despite correct earlier controls warrants examining the association between the question and record.
* Both Elm and Cedar correct after the exchange shows sensitivity to the ordering. It does not identify a mechanism.

Other outcomes stay inconclusive. Inspect the stop and limit separately. Changing a name in the request can alter attention, wording, earlier output history and remaining budget. This cannot isolate any one mechanism, prove a cache change, estimate performance or establish generalization. All replies are retained under the same rules. There is no candidate selection, release gate, adjustment to the old grades or authorization to open another panel.

## Reproduction

Use the coordinator checkout and Python 3.10+ with tokenizers 0.22.2. The pure regression suite requires only the standard library. The tokenizer option also reconstructs all three questions and replays the two original responses. No model weights, native dependency, Git lookup or other prompt files are needed for replay.

~~~bash
R=Research/ProjectListOrder
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S "$R/test_study.py"
"$PY" -I -B "$R/test_study.py" --tokenizer "$T"
~~~

The original standalone probes accept only previously registered prompt hashes. Copy their exact sources to separate private trees, changing only the synthetic CLI digest table. G and K are the original **source-stage directories** with stage.json and every registered output. Choose unused B, D and OUT paths. Omitting --out below performs a read-only stage check. Verify these two stage hashes before building.

| Profile | SHA-256 of new stage.json |
|---|---|
| G64 | `4ecbdcd1cce549bae33aa527d027c56a8597bfd4f475555db5e66693aefc166c` |
| K32 | `c29426ccddd7825cbc66c423bcb952186aef35d82c49963d2c9d4b5c64e0e449` |

~~~bash
B="$PWD/.build/second/list-order-src"
D="$PWD/.build/second/order-01"
OUT="$PWD/.build/second/order-01-sealed"
python3 -I -B -S "$R/stage.py" g64 --parent "$G" --out "$B/g64"
python3 -I -B -S "$R/stage.py" k32 --parent "$K" --out "$B/k32"
~~~

Only the hardware coordinator builds and launches, within the existing exclusive queue. Use the same XCODE Release objects as K32-02, original Qwen3-14B-4bit-128K model directory, and queue-provided OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE flags, both set to 1. The collector requires AC, no swap-outs, monotonically ordered trials, valid process clocks, confirmed terminal poll races only, no sample interval above 1.5 s, and a sampled process estimate below 12 GiB. Short peaks can go unseen. These observations carry no time comparison or active KV equality claim.

~~~bash
bash "$B/g64/build.sh" "$XCODE"
bash "$B/k32/build.sh" "$XCODE"
"$PY" -I -B "$R/study.py" init "$D" --tokenizer "$T" \
    --g64 "$B/g64/oscilla" --k32 "$B/k32/oscilla"
~~~

Record the printed PIN outside D before launching. Run each index once in the registered order. Allow about 5–7 minutes for the six processes on the original host, in addition to build and verification time. Stop the series on any error. A changed answer to a changed question is a measurement. A control mismatch, synthetic private marker, resource failure or missing result disqualifies the comparison. Never repeat a started index.

~~~bash
for I in 0 1 2 3 4 5; do
    "$PY" -I -B "$R/study.py" run "$D" --pin "$PIN" --index "$I" \
        --g64 "$B/g64/oscilla" --k32 "$B/k32/oscilla" || break
done
"$PY" -I -B "$R/study.py" replay "$D" --pin "$PIN" --tokenizer "$T" --partial
"$PY" -I -B "$R/study.py" seal "$D" --pin "$PIN" --tokenizer "$T" --out "$OUT"
~~~

Keep the returned evidence_sha256 separately as EVIDENCE. Seal writes only bound metadata, numerical traces, attempts and redacted predictions to a new directory. A terminal failure can be sealed and still exits unsuccessfully. No contrasts are issued for a failed or partial series. A private temporary directory holds the raw prompt and CLI response only for collection.

~~~bash
"$PY" -I -B "$R/study.py" replay "$OUT" --pin "$PIN" --tokenizer "$T" --evidence "$EVIDENCE"
~~~

For a portable bundle retain this folder, ProjectG32Check/g32.py, its pinned scripts and helpers, the original tokenizer, and the published K32-02 index plus data/plan.json and the attempt, result and trace files for 12 and 13. The two in-memory sources come from the logbook generator and checked receipts. The checker reads no confirmation prompts. The programmatic entry point is `Study(tokenizer_path).replay(folder, pin, evidence)` with Path arguments for local files and directories.
