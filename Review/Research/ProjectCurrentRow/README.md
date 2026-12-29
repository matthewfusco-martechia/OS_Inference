# Does rounding the current row suffice to explain stop 48?

This is a single-decision **diagnostic**, limited to the already scored original 32,704-ID logbook. All indices start at zero. There is no launch authorization, release decision, timing claim or new question. No answer IDs, station names, stop preferences or expected responses are supplied to the decoder.

The [public join](../ProjectDigitAudit/README.md) found that K32/V64 and the full BF16 reader generate the same correct IDs 0–47. At 48 K32/V64 chooses stop 151645 over space 220 by 3.375 raw BF16 logit units. The full BF16 reader freely emits space, completes Elm and stops at 55. Narrowing both groups to 32 has already changed ID 43, so its later space is not a matched-history control. The schema-assisted answer is excluded.

## One numerical change

The frozen f00d709 reader computes ID 0 with MLX, then switches to the native decoder. Full BF16 uses KVCacheSimple, two dense planes per layer and a separate dense first attention pass. K32 uses six affine4 planes, BF16 current rows while reading the long prompt, then a native append **before** packed attention during generation. Equal emitted IDs cannot establish equality of the hidden states or of the two attention implementations.

At native step 47, the current input ID is 47, the cache position is 32,751, the count including that position is 32,752, and the result is ID 48. Only for that step, at all 40 layers, the candidate reads the existing post-YaRN BF16 key and projected BF16 value at the current position in place of the just-dequantized operands. The packed write stays in place. Every earlier row, all other steps, GQA5 partition order, online softmax source, native second pass, final projection, argmax and feedback path remain unchanged. Later layers' new rows and downstream outputs may change. This is a position-specific causal test on one known error. A deployable policy would need a content-independent rule and separate validation.

[GeneratedHistory](../ProjectGeneratedHistory/README.md) explicitly excludes the current row. [LayerHistory](../ProjectLayerHistory/README.md), the question and tail studies, and [FitTrial](../ProjectFitTrial/README.md) change earlier prompt paths. CrossHistory supplies prior output IDs. SharedReceiver tests other prompts, reuse and cancellation. No other outcome is substituted for this experiment.

## Three one-use jobs on one executable

| Index | Selector | Native work at step 47 |
|---:|---|---|
| 0 | off | Stock GQA5, record current operands and output |
| 1 | shadow | Stock and instrumented GQA5 with substitution disabled, reduce the instrumented output |
| 2 | bf16 | Stock, masked shadow and that same instrumented pipeline with the substitution enabled, reduce the selected output |

All modes capture the same score witness at 48, including argmax and input/output ring receipts. The two controls must match all 64 original greedy IDs, first stop, all 240 K32 planes before and after decode, and the complete earlier choice-01 witness. This includes the finite-vocabulary payload digest. Only pre-stop text earns answer credit.

* The original partial buffers have 1,024 partitions per head. Require at most 256 per head and use disjoint banks of 10,240 slots. Bank zero always feeds the original second pass. In the two experimental modes, bank one holds the stock result on the **same layer inputs**. In the candidate, bank two holds the disabled shadow. Every BF16 partial, sum and maximum must match between stock and shadow, including in the candidate after lower layers diverge. Only the column 32751 modulo blocks may differ when enabled. A compiler-induced mismatch blocks interpretation.
* The host checks every traced shadow operand against the decoded current packed codes and BF16 metadata and every selected operand against the live BF16 words. A signed-zero or rounding discrepancy can conservatively reject a run. Require changed K and V inputs. Both controls also match each layer's input and attention signatures. The candidate must match inputs up to and including the first changed attention output, where an allowed partition must actually differ.
* All runs check the original packed prefill, recheck its prefix after decode, and compare a separate 32,751-row slice across runs. This last digest is evaluated **after draining**, excluding the current row. It does not observe transient cache contents mid-command. The archived full BF16 and K32 layouts have no comparable cross-profile snapshots. Raw operands and logits never appear in exported receipts.
* A valid changed attention output followed by the same stop falsifies sufficiency of this local intervention here. A better margin alone earns no credit. Recovery requires exact unchanged IDs 0–47, a space at 48, all eight original fields and the exact unassisted full-BF16 ID sequence through stop 55. Positional, literal slot, presence and formatting losses remain visible. Neither outcome identifies all causes of the original error.
* The ordinary K32 allocation is 1,643,642,880 bytes. Separate aligned audit storage is 4,259,840 bytes per process, including scores, witnesses and selector. Reusing partial-buffer slack adds no history allocation. These figures do not bound total residency.

## Offline checks

From the review root with Python 3.10+ run the first command for the portable suite. It uses the public controls, a synthetic digit decoder and in-memory trace mutations. Keep this folder, the pinned DigitChoice and ChoiceMargin dependencies, and the published precision, groups-comparison, k32-02, order-01 and choice-01 packages.

~~~sh
R=Research/ProjectCurrentRow
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --check-source -v
python3 -I -B -S "$R/stage.py"
~~~

The latter two commands also use the private stagers and read-only, no-fetch local source blobs. The expected dry stage SHA-256 is 5c0b39dd01b166742e3a42eeb3eef502380c71e74e66fb1c3e406a04b4aa75e5. The tests do not run a compiler, native engine or model.

## Coordinator only

Use a new private SLOT under .build, an unused work directory D, a separate export OUT, the pinned offline interpreter PY and tokenizer T. Use the original **project-release** Xcode products matching all 20 linked objects. The registration rejects a changed object set.

~~~sh
XCODE=../project-release/Apps/BaselineBench/.build/xcode
python3 -I -B -S "$R/stage.py" --out "$SLOT"
bash "$SLOT/build.sh" "$XCODE"
"$PY" -I -B "$R/study.py" init "$D" --tokenizer "$T" --cli "$SLOT/oscilla"
~~~

Record the printed plan PIN before work. Each separate supervised launch requires the original AC, no-swap and exclusive M5 controls, OS_CORE_QUEUE=1, OS_LOCAL_M5_QUEUE=1, OS_REQUIRE_POWER=1 and OSCILLA_MODEL_DIR pointing to the registered 128K model. The collector sets OS_CURRENT_ROW. Use I=0 then 1 then 2, reviewing each receipt before another launch. No retry, continuation after failure, or automatic scheduling. The inherited sampler requires two observations, gaps at most 1.5 s and confirmed exit-only misses. Sampled, native resident and footprint, and reported prefill peaks must each be below 12 GiB. Sampling cannot exclude transient peaks.

~~~sh
"$PY" -I -B "$R/study.py" run "$D" --pin "$PIN" --index "$I" --cli "$SLOT/oscilla"
"$PY" -I -B "$R/study.py" replay "$D" --pin "$PIN" --tokenizer "$T" --partial
"$PY" -I -B "$R/study.py" seal "$D" --pin "$PIN" --tokenizer "$T" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" --pin "$PIN" --tokenizer "$T" --evidence "$SHA"
~~~

Record evidence_sha256 externally as SHA after sealing a complete or terminal series. A scored negative or invalid study preserves the failure and exits nonzero. An unattempted suffix stays pending. For an executable-free replay, load study.py via runpy and call Study(Path(tokenizer)).replay(Path(data), pin, evidence). Read status, scored, failures and pending, then cases[2].result only if scored. Meanings are recovery, scored_negative, invalid or pending. No status qualifies for deployment or unseen evaluation.
