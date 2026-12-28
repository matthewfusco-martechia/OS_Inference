# Four-document K32 prefill check

This trial asks whether the native M5 prefill path preserves the previously screened K32/V64 answers and active cache, and improves time to first ID. Both arms use one new executable and the same Release objects as K32-02. A reference process runs the original prompt path. A native process uses the new projection, fused feed-forward and attention paths. Both use the previous native K32 decoder. This study never changes the earlier precision or quality decisions.

Each process starts fresh with exactly 32,704 prompt IDs, no prefix reuse and 64 forced predictions including any predictions after a stop. The input bytes include a final newline only for the two synthetic agents. Each input has a complete earlier K32 prediction stream. These are previously seen inputs. The agents also share a public prefix, so four requests do not constitute four independent projects.

| Input | K32-02 index | Diagnostic pair | Timed pair |
| --- | --- | --- | --- |
| agent_a | 14 | 0 reference, 1 native | 8 native, 9 reference |
| agent_b | 4 | 2 native, 3 reference | 10 reference, 11 native |
| archive_logbook | 12 | 4 reference, 5 native | 12 native, 13 reference |
| archive_dictionary | 11 | 6 native, 7 reference | 14 reference, 15 native |

## Rules locked before execution

* Match the K32-02 plan and externally recorded evidence. Replay the four previous pairs, including each G64 control identity, and bind every other file by checksum and attempt chain. The four K32 outputs are the accuracy anchors. Every fresh output must reproduce all 64 IDs. Check the prefix through the first 151643 or 151645, strict score, positional fields, numeric slots and unrelated private markers. Previously wrong answers must remain visible in these comparisons.
* Confirm both arms' 16 chunks, width 2,044, 680 appends, history pitch 33,792 and final cursor 32,767. Native requires 3,120 projections, 195 projection tails, 585 histories, 39 history tails and 624 fusions. Reference requires zero for all five specialized counters. Reject any missing or extra diagnostic output.
* In the first eight processes independently verify the registered [logical cache layout](../ProjectActiveKV/README.md), 240 digest entries at each stage, the unchanged prompt prefix after decoding and the final 32,767 active rows. Compare every plane across each pair. There are 48,640 bytes per active token. The verifier can check ordering, metadata and paired digest equality. Without raw tensors it cannot establish the contents of device memory independently.
* Reject an incorrect command, changed calibration or checkpoint, process failure, sleep or clock drift, power failure, swap-out, polling gap over 1.5 seconds, unexplained missed sample or sampled resident peak at or above 12 GiB. Only confirmed exit polls can be missing. Report those counts, footprint, allocated bytes and sampled peak. Short-lived peaks can occur between samples.
* Stop on the first failed attempt, drift or eligibility violation. The last eight processes have no digest work. Finish all four timed pairs even if an earlier one is slower. A positive timing screen requires lower first-ID time in **every** timed pair and no increase in the arithmetic mean of forced completion times, derived from first-ID time plus 63 divided by the reported decode rate. Report first-text, rate and sampled memory separately. There is only one timed observation per arm per input. This cannot establish tail latency, natural-stop timing, generalization or release readiness.

## Prepare and run

Use this repository's root, the matched Python interpreter with tokenizers 0.22.2, the registered Qwen3-14B-4bit-128K tokenizer and the original macOS web2 dictionary. The CPU tests synthesize output streams, route markers, plane digests and process samples. The optional tokenizer check reconstructs only the four seen inputs used in this study.

~~~bash
R=Research/ProjectFastK32Check
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S "$R/test_fast.py"
TOKENIZERS_PARALLELISM=false "$PY" -I -B "$R/test_fast.py" --tokenizer "$T"
~~~

Only the device queue owner prepares the separate ProjectFastK32 stage and builds it with the matching Xcode dependencies. Set S to that private stage, STAGE to the independently recorded SHA-256 of stage.json, OLD to the complete 18-process K32-02 records directory and OLDSHA to its externally recorded evidence_sha256. The previous screen directory contains only the plan and the original attempt, result and trace files. Use a new private D.

~~~bash
OLDPIN=da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10
OLDSHA=ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b
"$PY" -I -B "$R/fast.py" init "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --tokenizer "$T" --cli "$S/oscilla" --stage-pin "$STAGE"
~~~

Save the returned plan SHA-256 externally as PIN before any process starts. For each I from 0 to 15 in order, run once under the exclusive M5 lock with both OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. The runner sets OS_FAST_K32 and OS_FAST_K32_AUDIT from the frozen schedule, supplies the original prompt bytes and verifies the ten checkpoint inputs before and after each process.

~~~bash
"$PY" -I -B "$R/fast.py" run "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --cli "$S/oscilla" --index "$I"
~~~

An exclusive synced marker consumes the attempt before launch. No started index may be retried. A nonzero exit records the failure phase and exit status without retaining raw stderr. An interruption can leave only the marker. Either stops the study and allows a partial seal. Retain every attempt. Never manually complete a failed receipt.

## Replay and export

Replay needs the two record directories, Python with the registered tokenizer and web2 dictionary, this checker, the original ProjectActiveKV, ProjectSelective and ProjectG32Check Python helpers, the pinned scripts tree, docs/prefill/project-quality/manifest.json and docs/prefill/project-cycle/evidence/groups-comparison/records/plan.json. No weights, GPU, external process, native executable, stage folder or new confirmation panel is used.

~~~bash
"$PY" -I -B "$R/fast.py" replay "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R/fast.py" seal "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T" --out "$OUT"
"$PY" -I -B "$R/fast.py" replay "$OUT" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T" --evidence "$SHA"
~~~

Use a new OUT outside D. Save the returned evidence_sha256 as SHA externally. The compact export contains plan.json and the redacted numbered attempt, result and trace receipts for the catalog. It contains no raw prompt, decoded answer, weight, cache tensor or absolute path. Append --partial for a stopped study. A recorded failure returns exit 1 even after successfully writing and verifying its partial export. A successful prefix remains provisional and cannot be sealed. Keep all reports outside the records directories.

Place OUT alongside the earlier K32-02 capture. For a portable catalog, import the parent as a selective study first and the sealed child into the **same evidence bank** under a separate study name. The catalog can then resolve the parent by its plan and evidence digests. For direct replay of the catalog copy, set OLD to the parent study's data directory and use the child study's data directory as OUT. Avoid adding child files inside OLD. The parent evidence hash above is an external registration input and is retained verbatim in the child plan.
