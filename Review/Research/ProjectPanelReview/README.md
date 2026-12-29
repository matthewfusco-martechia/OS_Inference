# Reviewing the name and position diagnostic

[review.py](review.py) adds within-document token comparisons and error categories to the [registered panel replay](../ProjectSelective/panel_check.py). It handles the 16 diagnostic requests only. It never runs a model, loads a tokenizer, reads the panel answer key, invokes the primary checker or enters the confirmation phase. The tests use invented records only.

## Inputs and commands

Keep the original G64 trial folder D and the complete JSON output R from the pinned primary replay separate. Use its externally recorded plan PIN and evidence E. Retain the SHA-256 of the exact replay JSON bytes, including the final newline, as RS. The paired input likewise takes a trial folder P, its replay PR and three digests. Keep each digest outside the directory it authenticates. The paired folder must include its own fresh G64 measurements.

~~~bash
A=Research/ProjectPanelReview
python3 -I -B -S "$A/review_test.py"
python3 -I -B -S "$A/review.py" --control "$D" "$PIN" "$E" "$R" "$RS"
python3 -I -B -S "$A/review.py" --control "$D" "$PIN" "$E" "$R" "$RS" \
  --paired "$P" "$PPIN" "$PE" "$PR" "$PRS"
~~~

Add --partial for an explicitly partial replay. A paired comparison still requires the complete standalone control. A candidate trial without its fresh matched G64 trial contributes no contrast. The report shows scored and planned denominators, including zero for unmeasured documents. A quality regression remains reviewable through the first failed pair. Resource or privacy failures invalidate this add-on review.

After each command inspect the replay’s failures, including on the final pair. The frozen runner can return success for a process that completed with a lost answer. The [catalog](../ProjectOutcomes/catalog.py) rejects any measurement after the first resource failure, privacy failure or lost pair, including a single extra process. A final loss closes the study as stopped even if the last scheduled command ran. Require a complete paired replay with no failures and a true paired_quality_preserved flag for a preservation claim.

The [report](../ProjectOutcomes/report.py) matches the registered control by both plan and evidence digest. Without a unique completed control, or on a memory or privacy failure, it retains the status and withholds the extra comparisons. The catalog still requires the registered parent before it will import any paired study. Only the diagnostic prompts are eligible for model execution here. The CPU fixture validator regenerates the fixture set for integrity checks. No model answers on the separate confirmation set are authorized by this diagnostic.

The checker verifies the diagnostic plan and stage, replay and evidence digests, trial ordering and trace chain. It rehashes the prediction IDs and checks every repeated G64 ID including forced tokens after the stop. It recomputes the singleton score, first changes and four contrasts. The externally pinned primary replay supplies the visible decoding, target, other-station attribution, safety checks and prior screen qualification. It is essential to retain that original replay. Rehashing an untrusted JSON summary does not establish provenance.

## Reading the contrasts

E and A mean Elm and Ash. Positions 0 and 1 start at input indices 14,050 and 18,138. A change of +1 means a strict gain going from Elm to Ash at a fixed position, or going from early to late for a fixed name. A reversal requires two opposite nonzero changes within one document. In a binary two-by-two table the two reversal flags describe the same diagonal interaction. Count it once. Direction flips between G64 and another profile are reported separately.

All four cells share one document and answer. Four documents are the independent units here. A name edit also changes the query. Moving the record changes its distance from the question, its more distant neighbors and the location of a neutral line. No contrast alone identifies a mechanism.

The first difference is a zero-based index into all 64 forced predictions. The phase distinguishes the first ID, a later pre-stop ID, the stop boundary and a change after a shared stop. A null value means all 64 IDs match. First digit error compares only the sequence of visible digits, so whitespace, punctuation or labels can fail the format check while preserving the digit sequence. A final extra digit has index 6. These annotations never grant score credit. The primary scorer accepts outer whitespace, so the separate unpadded_six flag records that distinction. A matching answer does not establish an equal internal state.

## Existing decision boundaries

| Evidence | What a pass establishes | What remains open |
|---|---|---|
| [Seen screen](../ProjectSelective/screen.py) | Nine pairs including the short anchor. All 512 long G64 IDs reproduce. More long fields or strict answers with no lost field, raw slot, strict, format, visibility or stop check. No foreign ticket or resource failure. | Quality eligibility is separate from timing. The long time check uses means for TTFT and forced completion. No first-stop timing or active cache comparison. |
| [Reverse-order repeat](../ProjectSelective/repeat.py) | The same executable and all 64 IDs per arm must reproduce. Each order and size must pass both mean timing comparisons for repeat_screen_passed. | Two observations cannot establish tail latency. A profile can enter the panel using the first quality screen alone. |
| [Diagnostic and confirmation](../ProjectSelective/PANEL.md) | Paired preservation checks complete coverage and absence of regressions. Confirmation has two independent lists and two journals. | Preservation does not require an improvement. Confirmation registration requires the qualifying seen screen and does not require a paired diagnostic pass. Enforce a separate decision before opening confirmation. |
| [Query recovery](../ProjectQueryRecovery/README.md) | Six misses and six correct checks. Each fresh original must reproduce 64 IDs. A recovery needs six visible digits then an ordinary stop. Each miss must recover or stay identical through stop. At least one unedited recovery is needed in each document. | This changes prompts. It neither qualifies an arithmetic profile nor answers whether cache reuse is safe. |

Before any new diagnostic, freeze one profile and declare its required quality gain, acceptable timing and resource limits and the handling of incomplete trials. Keep all failed attempts. This add-on does not grant advancement.

## Proposed same-profile cache check

1. Register a separate audit build and an uninstrumented timing build from the same checkpoint, tokenizer, positional settings, chunk schedule, kernels and explicit ordered widths. K32 means key 32 and value 64. V32 means key 64 and value 32. The current probes are single-turn only. Require explicit reader support before testing reuse. Keep the profile in the cache identity and reject mixed formats before accessing a mapping.
2. Use fresh, already seen 8K and 32K prompts. Require both builds to produce their own profile's same 64 IDs. For stop-aware runs register a separate fresh reference through the first ordinary stop. Synchronize the device and read actual cache planes after prompt logits and at final delivery. Audit in a distinct process outside the timing comparisons.
3. Hash a framed header and the active bytes in layer, K then V, codes then scales then biases, head and token order. Include layout, dtype, token count and per-plane strides. Omit padding. Each of 40 layers and eight KV heads uses 64 packed bytes per tensor plus two BF16 coefficient arrays. Per-head strides for codes, scales and biases are 64/8/8 bytes at width 32 and 64/4/4 at width 64. Both asymmetric layouts have 48,640 active bytes per token. Their allocation sizes alone cannot distinguish them. The final active count for N inputs and k delivered predictions is N+k−1, including the stop in k.
4. For a separately authorized reuse test, assemble the logical active history from the granted public rows and that session's actual private tail. Compare per-plane hashes, combined digest, byte counts, predictions, visible answer and stop to an independent fresh run **within the identical profile**. Test both session orders, unauthorized or changed-width misses, a changed private suffix, cancellation before publication and clean retry. Check all surviving branch digests and require no commit on denial or cancellation.
5. Deliberately reject swapped K and V metadata, changed active coefficients, a stale profile, a different owner and a one-row error. Mutating unused padding alone must leave the logical digest unchanged. Preserve only digests, counts and synthetic token evidence. Do not compare raw K32 and V32 bytes to G64 as an equality criterion.
