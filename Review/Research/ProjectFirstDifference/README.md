# Does a specific distractor change the first digit?

Only two previously seen archival documents enter this diagnostic. The hypothesis concerns the first token emitted for the unchanged Elm question. No engine changes, score corrections, unseen evaluation or release decisions are registered here.

## Why start at the first token?

The [history replay](history.py) checks a fixed inventory under [project-cycle evidence](../../docs/prefill/project-cycle/evidence). It reads the two original wording files, three study plans and a selected set of saved responses. It never calls the previous prompt generators. The optional K32 input is a pinned partial report, with control ID digests checked against the archive. It supplies no independent raw K32 predictions.

| Archived singleton query | Elm code | Returned for Elm and Maple | First incorrect Elm ID index | First difference between the two forced streams |
|---|---|---|---|---|
| Dictionary | 861026 | 710593 | 0 | 47 |
| Logbook | 777874 | 509424 | 0 | 15 |

Both visible replies in each row are identical through the first stop at index 6. Their first wrong digit is already present at the prompt-to-logits step, before any generated token can be fed back. Repetition or drifting format farther into generation cannot explain that initial choice. The output alone reveals neither a layer nor the affected attention or cache operation.

Other archived tasks fail differently. On the dictionary list the first G64 digit run is 8610593. G32 and BF16 first differ from G64 at index 4. On the logbook list the difference starts at index 0, with a non-digit in G64. On the project baseline and Agent B, all four G64 number fields appear in order in the G32 output, despite a non-digit at index 0, further digits and no stop within 64. In the optional K32 snapshot both of these answers first differ at index 31, after the stop at 27. A formatting failure and a wrong first digit need separate tests. These digit runs leave the official scores untouched.

## Frozen intervention

Change one input ID to 16, the digit 1, which starts no station code in either document. Keep all positions, surrounding text, suffix digits, question and 32,704-token schedule fixed. The six-digit record is unique before replacement and the new code was absent. Positions below are zero-based. Elm stays at 14050. Direct questions differ from their Elm counterpart only in the station name at 32679.

| Edited record | Edited ID index | Dictionary | Logbook |
|---|---|---|---|
| Maple | 22866 | 710593 → 110593 | 509424 → 109424 |
| Oak | 27432 | 854069 → 154069 | 492476 → 192476 |

Oak provides a disjoint edit to the same new digit. Its record has a different starting digit, position and context, so this checks sensitivity to one other record only. The two documents are the units. Each run is an independent launch of the stock G64 CLI with zero reuse, 64 forced predictions and the original 128K model policy. Budget 12 fresh 32K processes, roughly 10–12 minutes plus input verification on the original host.

| Indices | Requests in order |
|---|---|
| 0–1 | Unedited Elm, dictionary then logbook |
| 2–3 | Direct edited Maple in dictionary, direct edited Oak in logbook |
| 4–5 | Elm with Oak edit in logbook, Elm with Maple edit in dictionary |
| 6–7 | Direct edited Oak in dictionary, direct edited Maple in logbook |
| 8–9 | Elm with Maple edit in logbook, Elm with Oak edit in dictionary |
| 10–11 | Unedited Elm, logbook then dictionary |

Stop on any invalid record or failed control. The first and last unedited answers for each document must match all 64 archival IDs including post-stop IDs. The archive used shared state for these queries, making fresh agreement an explicit requirement. Each direct edit must produce its new bare six-digit code and stop. The checker rejects reuse, mismatched prompt bytes, inactive edited codes or unrelated synthetic ticket markers in forced output, swap-outs, power changes, incomplete sampling or sampled peak at or above 12 GiB. An old Maple answer to Elm on the new Maple document would be a negative retrieval result. By itself it would not establish residual state across fresh processes.

The prespecified positive outcome requires both Maple edits to move Elm's first ID to the new digit and both Oak edits to leave Elm unchanged through stop. The five unchanged Maple suffix digits are reported separately. Even a whole matching string tests the influence of only its changed first digit. Other valid combinations are inconclusive. A failure to track cannot establish absence of stored content. No inference about a particular layer, K or V quantization, position treatment, or generalization is justified. A later mechanism test would need matched prefill logits and a separately isolated intervention.

## Offline checks

Use the trusted checkout and offline Python with the original tokenizers package and pinned tokenizer.json. The history script alone uses only the standard library. The optional --k32-prefix argument accepts the original k32-02.replay-5 receipt only. Neither replay needs any weights or a build.

~~~bash
R=Research/ProjectFirstDifference/first.py
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S Research/ProjectFirstDifference/history.py
"$PY" -I -B Research/ProjectFirstDifference/first_test.py --tokenizer "$T"
~~~

## Optional device collection

Set D to a new private folder and CLI to the unmodified stock executable with SHA-256 7bde10beeacaffb3ce3ea487a7f522f91c68956d7ae2cb6efb7c2975631cec90. Use the existing Qwen3-14B-4bit-128K directory as OSCILLA_MODEL_DIR. Check and retain the plan pin externally before any execution.

~~~bash
PIN=3d77c364da956ed98eea8539112ff4a6974f0a804ce1d9eeb9caab7cbe9ffee5
test "$("$PY" -I -B "$R" init "$D" --tokenizer "$T")" = "$PIN" || exit 1
~~~

Only run launches inference. Hold the exclusive M5 Pro queue with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1, on AC power. Run one ordinal I at a time, 0 through 11, stopping on the first failure. The runner hashes all ten checkpoint assets and the CLI before and after each process and consumes an index before launch. Failed launches cannot be retried in place.

~~~bash
"$PY" -I -B "$R" run "$D" --pin "$PIN" --index "$I" --cli "$CLI"
"$PY" -I -B "$R" replay "$D" --pin "$PIN" --tokenizer "$T" --partial
~~~

For final replay omit --partial and retain the printed evidence_sha256 outside D. Recheck the complete redacted folder against that digest.

~~~bash
"$PY" -I -B "$R" replay "$D" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R" replay "$D" --pin "$PIN" --tokenizer "$T" --evidence "$SHA"
~~~

Prompt IDs and decoded text are removed on capture and restored in memory to verify native stdout digests. Keep the complete D, this directory, ProjectRecall/recall.py, ProjectG32Check/g32.py, the original scripts tree and the historical inputs listed in history.py at their repository-relative paths. Replay checks internal consistency against the recorded hashes. The stock CLI supplies no active KV digest or remote attestation. Sampled memory can miss transient peaks. No speed comparison is planned.
