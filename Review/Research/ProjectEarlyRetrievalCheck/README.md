# Final prompt keys on the three seen order questions

This is a fresh-process, K32/V64 diagnostic on **one document** from [order-01](../ProjectListOrder/README.md). It tests whether using BF16 keys for the final 64 prompt positions during native decoding can correct an error that begins before the missing eighth answer. It never supplies an answer, edits a question, changes the 64-ID limit or reuses a cache.

## Frozen series

| Indices | Question | Archived K32 reply | Requirement for the BF16 arm |
|---|---|---|---|
| 0, 1, 2 | Sham | 6/8, Elm in Birch's slot, stop at 48 | Recover Birch in slot seven and increase the original score |
| 3, 4, 5 | Original | 7/8, stop at 48 | Increase to eight correct positions |
| 6, 7, 8 | Exchange | 8/8, stop at 55 | Preserve the exact response under the original scorer |

Indices and stop offsets start at zero. Slots start at one. Each row runs reference, shadow, then bf16 with one binary and a new process each time. Both controls must reproduce every archived ID, including after the first stop. Shadow must match reference on all 240 active prompt planes and all 240 final planes. The candidate must match the prompt planes, first ID and shadow's full sidecar and sampled-word digests. The [frozen probe](../ProjectEarlyRetrieval/README.md) checks coverage and final-state consistency. It leaves all cache writes and values on their original paths.

The original positional and strict scores use only pre-stop output. Check each station for lost positional or raw-slot credit. Also hold for changed ordinary stop ID, lost visibility, malformed or degraded format, fewer numeric runs or strict loss. **Presence anywhere is a separate retention check.** Sham currently includes Elm's digits in the wrong slot. Replacing them with Birch and stopping would gain a position but lose Elm entirely. This is a supplemental hold. Post-stop IDs never supply missing digits.

Keep the complete ID trajectories, differing indices, changed final planes and same-history flags. An earlier divergence changes the history at index 42 or 48 and prevents attributing the later decision to an isolated step. A successful screen carries no timing, independent confirmation or deployment qualification. Neither outcome changes the earlier scores.

## CPU checks

Run from the project-cycle2 root. The first command uses synthetic counters and cache digests, plus the three public sealed prediction streams. The optional tokenizer check also reconstructs the authorized logbook inputs and replays the complete parent. It uses Python 3.10+ and tokenizers 0.22.2.

~~~sh
R=Research/ProjectEarlyRetrievalCheck
PY=../inkling-native/.build-inkling/m5-backends-01/pbench/backend/venv/bin/python
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S "$R/test_study.py" -v
"$PY" -I -B "$R/test_study.py" --tokenizer "$T" -v
~~~

## Queue owner only

Use the original 128K profile and the [separate build](../ProjectEarlyRetrieval/README.md) whose stage.json SHA-256 is f0dc7a74a5337d84e3f7e0d35dec5c1df710975c4b6dd23ce7bb8bbcdd1f1524. Set B to the absolute build directory and use unused D and OUT. Check stage sources, linked-object receipt and executable before registration. Save the printed plan pin separately before launching. The runner selects OS_EARLY_KEYS internally.

~~~sh
D="$PWD/.build/second/early-01"
OUT="$PWD/.build/second/early-01-sealed"
"$PY" -I -B "$R/study.py" init "$D" --tokenizer "$T" --cli "$B/oscilla"
~~~

Inside the existing exclusive M5 queue with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE both 1, launch **one index per call**, in order. The existing collector requires the registered host, ten-file model binding, AC, no swap-outs during the guarded intervals, consistent clocks, at least two valid memory samples, at most a confirmed terminal poll miss and gaps at most 1.5 seconds. Sampled peak must remain below 12 GiB. Peaks between samples are unobserved. The audit copies and hashes additional buffers.

~~~sh
for I in 0 1 2 3 4 5 6 7 8; do
    "$PY" -I -B "$R/study.py" run "$D" --pin "$PIN" --index "$I" --cli "$B/oscilla" || break
done
"$PY" -I -B "$R/study.py" replay "$D" --pin "$PIN" --tokenizer "$T" --partial
~~~

Stop immediately on failure. Never retry a started index or launch pending jobs after a failed check. An unfinished, failure-free series cannot seal. A terminal hold, including a failed first triplet, can seal. A bare attempt is an interruption. A torn or tampered file is rejected. The following commands print JSON and exit 1 for a recorded failure. Save evidence_sha256 separately as SHA even for failures.

~~~sh
"$PY" -I -B "$R/study.py" seal "$D" --pin "$PIN" --tokenizer "$T" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" --pin "$PIN" --tokenizer "$T" --evidence "$SHA"
~~~

The export contains the plan, chained attempts, redacted result JSON, digest receipts and fixed numerical poll summaries. Prompt IDs and decoded text are null. There are no raw process dumps, paths, cache buffers, model files or witness values. The original stdout checksum is reconstructed through the pinned tokenizer. Well-formed wrong replies keep all 64 IDs. Malformed outputs, foreign private markers and collector exceptions stop with a bounded failure code.

## Offline integration

Use runpy.run_path on study.py and call Study(tokenizer_path).replay(folder, pin, evidence) with Path arguments for the tokenizer and sealed data. Check the supplied pin, evidence_sha256 and parent linkage. A stopped entry has complete=false and nonempty failures. Cases retain the frozen score and raw ID list. Triplets show their comparison and quality holds. Pending indices record unobserved jobs.

Keep the original directory layout for this checker, ProjectEarlyRetrieval/review.py, ProjectActiveKV/logical.py, ProjectListOrder, ProjectG32Check/g32.py and the latter's pinned script dependencies. Include the original tokenizer, order-01 index, verified report and data, and the K32-02 index, plan, attempts, results and traces 12 and 13. The unit tests also use ProjectEarlyRetrieval/test_review.py and stage.py. Replay needs no binary, checkpoint weights, Xcode, private working tree or confirmation material.
