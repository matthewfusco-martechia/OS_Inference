# A single separator after an early stop

This is an **opt-in structured-output diagnostic** on two previously seen logbooks. It cannot change the unassisted K32 or G64 scores, qualify a release, open a reserved panel or reverse an earlier failure. Both documents were used before this rule was chosen. The name held_out_logbook comes from the old wording study.

## Registered question

If the first ordinary stop arrives immediately after seven complete codes, will the model generate the requested final code after one required separator? The caller declares an eight-item list of six-digit numbers with ASCII spaces. The [rule](Boundary.swift) sees the declaration, preceding generated IDs and the next greedy ID. It has no access to the input, document identifier, retrieval target, logits, cache or evaluator. No digit is supplied by the rule.

With the pinned tokenizer, the format uses one ID per digit and one per space. The first seven items occupy 48 IDs. Both arms drain the native decoder after predicting ID 49 and withhold that ID from the output callback. The first call has consumed the prompt and 48 generated IDs. There is no queued step that could have consumed ID 49. The second call uses the same buffers at that cursor with a budget of 16 IDs including the withheld slot.

* In **shadow**, emit and consume the raw greedy prediction.
* In **on**, replace that prediction with a space only if it is 151643 or 151645 and the 48 preceding IDs are exactly seven six-digit fields with single spaces. An earlier stop, malformed prefix, complete answer or any other prediction leaves the entire stream alone.

The [two-call wrapper](Split.swift) emits 64 IDs total. The first call's withheld prediction is counted once. The final native history has 32,767 active tokens and the final predicted ID remains outside it. Each call checks consumed-prefix agreement. This is a cursor check. It does not establish byte equality of cached planes. Parsing the text after an earlier stop without changing the next input would answer a different question.

| Indices | Earlier document | KV group widths K/V | Modes |
| --- | --- | --- | --- |
| 0, 1 | held_out_logbook | 64/64 | on, shadow |
| 2, 3 | held_out_logbook | 32/64 | on, shadow |
| 4, 5 | archive_logbook | 32/64 | shadow, on |
| 6, 7 | archive_logbook | 64/64 | shadow, on |

Eight fresh 32,704-ID processes produce four pairs on two documents. No trial uses a prior process's cache. Each shadow and each inactive intervention must match **all 64 IDs** from the same profile's earlier unassisted trace. A triggered intervention must match that trace through all 48 preceding IDs and the withheld prediction. The newly generated suffix can change. Any discrepancy in the raw boundary, intervention or cursor invalidates the comparison.

Score the visible reply before its first emitted stop with the frozen positional and whole-answer scorers. Also inspect literal token shape, raw numeric slots, a subsequent stop and foreign markers throughout the stream. An eighth field counts as recovered only if it is correct and the pair passes. A fill from another station, an unknown value, a malformed or absent field, an extra suffix, a missing stop, any earlier field loss or a leaked ticket is a failure. Report exact-answer gains separately. Stop on first harm. Keep the incomplete pair and all earlier attempts, including unfavorable results. Sampling enforces the previous AC, swap and chronology checks and an estimated resident peak below 12 GiB. A confirmed final exit poll is counted separately. Brief peaks can escape sampling. This intervention is descriptive and makes no latency or generalization claim.

## CPU preparation

Work from the repository root with Python 3.10 or later. Set PY to the interpreter with tokenizers 0.22.2, OSCILLA_MODEL_DIR to the aligned 128K profile and XCODE to the Xcode tree containing the original matched Release dependencies. The tests use synthetic streams and the optional registered tokenizer. They never launch an engine.

~~~bash
R=Research/ProjectSchemaStop
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S "$R/schema_test.py"
"$PY" -I -B "$R/schema_test.py" --swift --stage --tokenizer "$T"
~~~

The second command exercises the CPU callback and eligibility tests, renders sources in memory, parses generated Swift syntax, and regenerates exactly the two old inputs for digest checks. It requires Swift and the frozen Git blobs. The synthetic tests cover stops in every slot, absent stops, malformed prefixes, wrong raw/selected identities, cancellation, wrong answer types, post-stop changes, cursor drift, incomplete pairs, provenance, power-related accounting and termination after a failure.

## Queue owner only

Use new private directories under .build and the same linked object identities as the earlier K32 screen. Stage modifies disposable copies of three Swift files. All MLX, C++, Metal and precision settings remain those of the corresponding original build.

~~~bash
B64=.build/schema-stop-g64
BK=.build/schema-stop-k32
D=.build/schema-stop-records
python3 -I -B -S "$R/stage.py" g64 --out "$B64"
python3 -I -B -S "$R/stage.py" k32 --out "$BK"
bash "$B64/build.sh" "$XCODE"
bash "$BK/build.sh" "$XCODE"
~~~

The G64 stage SHA-256 is 3a6c9766b13383c1b39ebeff00930028a048dfa82137c33011e2ea851d17c56e. The K32 stage SHA-256 is 643bf4622a5c29bd2a95df5617a46aa4a2ecb9833cace1d35fe5007e0963a11f.

Set OLD to an immutable **K32 screen records directory** with at least the first 14 completed processes and no incomplete attempt. Use the matching externally recorded plan_sha256 and evidence_sha256 as OLDPIN and OLDSHA. Do not append to this copy. Its prior results on other inputs remain independent of this diagnostic.

~~~bash
"$PY" -I -B "$R/schema.py" init "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --tokenizer "$T" --g64 "$B64/oscilla" --k32 "$BK/oscilla"
~~~

Save the returned plan SHA-256 externally as PIN before any run. For each I from 0 through 7, invoke the following once under the exclusive M5 queue with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE both set to 1. The runner passes --list 8 6 and an explicit --stop mode to the opt-in executable. The ordinary CLI is untouched.

~~~bash
"$PY" -I -B "$R/schema.py" run "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --g64 "$B64/oscilla" --k32 "$BK/oscilla" --index "$I"
~~~

## Offline replay

~~~bash
"$PY" -I -B "$R/schema.py" replay "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T"
~~~

For a stopped study use --partial. A saved adverse row produces a nonzero exit after reporting the failure. An unfinished attempt remains incomplete and cannot be retried. Save evidence_sha256 outside both directories, then append --evidence "$SHA" to replay a transferred copy.

Keep the two records directories, external pins, tokenizer JSON, Research/ProjectSchemaStop, Research/ProjectSelective/screen.py, Research/ProjectG32Check/g32.py, the pinned scripts tree, docs/prefill/project-quality/manifest.json and docs/prefill/project-cycle/evidence/groups-comparison/records/plan.json in their repository layout. Replay needs no weights, executable, Apple device, dictionary, Git history or new evaluation panel. It reconstructs the prior plan, checks the receipt chain and external digest of every prior file and replays specifically rows 8, 9, 12 and 13. Saved CLI records contain synthetic prediction IDs, hashes and measurements. Raw prompts and decoded text are omitted. No offline verification can directly observe a past device computation.

## Result on two seen logbooks

All eight processes [replayed successfully](../../docs/prefill/project-cycle2/evidence/schema-01/verified.json). Both cache widths already returned 8/8 on the first document, so the rule never intervened there. On the second, G64 remained at 4/8. K32 alone met the precondition. It predicted stop ID 151645 after the first 48 IDs. Consuming space ID 220 instead let the model complete the last code correctly. The first seven codes were identical.

This is a conditional recovery on a single known error. No new document was opened. Neither the unassisted K32 score nor the shipping decoder changes.
