# A query-only recovery test on two seen 32K documents

This experiment changes the wording of a request. The device, stock executable, G64 cache arithmetic, model profile, document and generation budget stay fixed. A successful result could justify a separate diagnostic on new inputs. There is no engine parity, speedup or release claim.

## Starting evidence

The four-row first-01 archive has plan SHA-256 3d77c364da956ed98eea8539112ff4a6974f0a804ce1d9eeb9caab7cbe9ffee5 and evidence SHA-256 dda2886219ba361b77005fdfc8c2128b897588230c6be9f0bb7ddbaaca9a56f0. Both fresh Elm controls reproduced all 64 prior predictions. The direct Maple edit yielded its new code. The direct Oak edit on the logbook yielded its new six digits followed by one additional digit before the stop. That failed the direct check. Neither Elm intervention ran, so the archive gives no evidence about the effect of a distractor edit on Elm.

The checker independently replays that prefix, requires precisely the failure at index 3 and uses the two **direct** requests as fixed inputs in this new test. The other ten requests come from [the original singleton archive](../../docs/prefill/project-cycle/evidence/recall). All selected requests have previous ID streams. Both documents have been seen, including their previous outcomes. No reserved prompt enters this study.

## Intervention

The transformation receives the original instruction only. It reads the requested station name and renders this single fixed template.

~~~text
Find the six-digit code for Station {name} in the document above. Match this line prefix.

[Station {name}] code =

Copy only the six digits, without any spaces.
~~~

The answer, surrounding text and list of stations never enter the transformation. The template contains no numeric answer hints. The first 32,656 input IDs and final nine chat-template IDs match in each pair. All factual records keep their exact positions. The repeated name in the source-style prefix stays at the original question's name position, 32,679. Each blank line is encoded as two single newlines for one-token names or one double newline for two-token names. The visible instruction remains the same apart from the name. Both arms have 32,704 prompt IDs, 64 forced predictions and zero reuse. Each launches a fresh process.

This intervention combines repetition of the requested name, matching the record's syntax and revised output instructions. It cannot identify the contribution of any one element.

## Registered order

Each pair runs both arms in consecutive processes. Exactly three of the six earlier misses and three of the six earlier correct requests start with the original wording. The right-hand column records the historical result.

| Indices | Request | First arm | Original answer |
|---|---|---|---|
| 0–1 | Dictionary Elm | Original | Wrong |
| 2–3 | Logbook Maple | Restated | Correct |
| 4–5 | Logbook Oak, first-01 edit | Restated | Wrong |
| 6–7 | Dictionary Maple | Original | Correct |
| 8–9 | Logbook Elm | Restated | Wrong |
| 10–11 | Logbook Oak | Original | Correct |
| 12–13 | Logbook Hazel | Original | Wrong |
| 14–15 | Dictionary Maple, first-01 edit | Restated | Correct |
| 16–17 | Logbook Birch | Original | Correct |
| 18–19 | Logbook Alder | Restated | Wrong |
| 20–21 | Logbook Cedar | Original | Wrong |
| 22–23 | Logbook Pine | Restated | Correct |

The two documents are the units. Questions, repeats and edits within a document share context. The 12 pairs cover all five wrong original singletons across these documents, one malformed edited singleton, and six previously correct checks. This deliberately selected set cannot estimate a population success rate.

## Decisions

Each fresh original must reproduce every previously recorded ID, including forced IDs after the first stop. Every answer is graded by the unchanged singleton scorer. The additional gate requires exactly the six correct visible digits with no whitespace or decoration and an immediate ordinary stop. There is no answer extraction, trimming for qualification, reranking or retry. A previous miss must recover exactly or preserve all its original IDs through the first stop, including the stop. Without a stop the comparison covers all 64 IDs. Any changed answer that remains wrong or any loss on a previously exact answer blocks advancement.

Qualification requires at least one original, unedited miss recovered on **each** document. The changed Oak record cannot supply the required logbook recovery. This makes the first pair necessary for qualification. Complete results require all 24 processes. The runner permits continued reporting after a quality failure. A baseline drift, provenance error, unrelated synthetic ticket or inactive edit, power change, swap-out, invalid memory sampling or sampled peak at or above 12 GiB stops collection. Do not repeat a consumed ordinal. All partial reports are diagnostic only.

Each pair reports TTFT and a forced-completion proxy derived from TTFT plus 63 divided by the logged decode rate. Differences are restated minus original. The stock CLI provides no timestamp at the first stop, so time_to_first_stop_s is null. The stop position, first-text clock and total process time cannot recover that missing measurement. Process memory is sampled and can miss brief peaks.

## Reproduction

Use this checkout with the prior [first-difference checker](../ProjectFirstDifference), its pinned scripts and historical evidence, an offline Python with tokenizers and the previously collected first-01 folder. FIRST must point to that exact redacted four-process folder. D must be new. T is the original Qwen3-14B-4bit-128K tokenizer. The CPU tests use synthetic new rows.

~~~bash
R=Research/ProjectQueryRecovery/recovery.py
T="$OSCILLA_MODEL_DIR/tokenizer.json"
PIN=4c88fb43b2bc435269911d181735689a771ed9310b78b2527642438b98ef7216
"$PY" -I -B Research/ProjectQueryRecovery/recovery_test.py --first "$FIRST" --tokenizer "$T"
test "$("$PY" -I -B "$R" init "$D" --first "$FIRST" --tokenizer "$T")" = "$PIN" || exit 1
~~~

Retain the pin externally before starting. Only run launches a device process. Under the exclusive M5 Pro lock, with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE both set to 1, AC power and the original model folder in OSCILLA_MODEL_DIR, issue this command once per I from 0 through 23. CLI is the original executable with SHA-256 7bde10beeacaffb3ce3ea487a7f522f91c68956d7ae2cb6efb7c2975631cec90. No build is needed. The four previous launches took 52–55 seconds each. Budget about 21–22 minutes in the CLI plus executable and checkpoint hashing before and after each process.

~~~bash
"$PY" -I -B "$R" run "$D" --first "$FIRST" --pin "$PIN" --index "$I" --cli "$CLI"
"$PY" -I -B "$R" replay "$D" --first "$FIRST" --pin "$PIN" --tokenizer "$T" --partial
~~~

For complete offline replay omit --partial. Retain the printed evidence_sha256 separately and add --evidence "$SHA" for later checks. The eligibility flag requires a complete valid report. A successful replay command alone does not indicate a quality win.

~~~bash
"$PY" -I -B "$R" replay "$D" --first "$FIRST" --pin "$PIN" --tokenizer "$T"
~~~

Store the plan, attempt markers, redacted responses and process traces together. Keep the first-01 input separately. Replay reconstructs prompts and decoded text in memory to check native output hashes. Code is loaded only from the checked-out source tree. The replay validates consistency with the registered evidence. The CLI supplies no active-cache hash or independent machine attestation.
