# K32 coefficient screen

This conditional experiment covers four scored questions from two documents. Each row of the table is three independent processes on one instrumented binary in **off, shadow, fit** order. Off preserves the K32/V64 writer. Shadow computes proposals while writing the original coefficients. Fit may replace K scales and biases on multirow prompt writes only. Current-chunk attention, last singleton, native decoder writes, model, order, scorer and feedback policy stay fixed.

| Indices | Question | Published control | Required fit result |
|---|---|---|---|
| 0–2 | Sham | 6/8, stop 48 | First change at ID 42, correct Birch and Elm |
| 3–5 | Second dictionary | 8/8, stop 55 | Preserve all IDs through stop |
| 6–8 | Original logbook | 7/8, stop 48 | First change at ID 48, recover Elm |
| 9–11 | Exchange | 8/8, stop 55 | Preserve all IDs through stop |

The name dictionary denotes the already published K32-02 job 06, called held_out_dictionary in the historical source table. Replay checks its exact second filler window and prompt digest. It never prepares further questions.

## Decisions

Every control must reproduce **all 64 original greedy IDs**, even beyond the first stop. Only pre-stop answers count for accuracy. Every fitted answer must preserve all previously correct official positions, raw positions and six-digit codes present anywhere, meet the exact eight-field format and stop with 151645 at index 55. A correct-position improvement alone fails. These clocks include diagnostic synchronization and the forced audit tail. There is no separate natural-process outcome or speed credit.

Every process includes an independent 240-plane logical snapshot at 32,704 and 32,767 rows plus a prompt-prefix integrity recheck after decoding. Off and shadow must agree in full. The three logbook controls must match [choice-01](../../docs/prefill/project-cycle2/evidence/choice-01/verified.json) roots. The dictionary has no earlier roots. Fit must exhibit different active state at both snapshots, preserve first-layer packed K codes and V planes on the same input, and demonstrate changed operands on both readers. The final first-layer equality check applies only when all 63 consumed predictions still agree. Later layers can receive different inputs after a changed read.

The [reader](../ProjectFitRead/Fit.swift.in) checks data types, geometry, guards and unchanged input buffers. Fixed source hashes establish which operands can change. The normalized zero same-input code/value and out-of-scope changes in [the decision rule](../ProjectRecoveryCriteria/criteria.py) rely on these source invariants and checks. The reader witnesses 5,120 historical prefill values and 5,120 native values at fixed coordinates. This does not independently re-run stock quantization or measure every coordinate in the model. Proposal totals need not agree between shadow and fit after the fitted reads start changing later inputs.

The series stops on its first failure. Only a measured, correctly instrumented candidate can be a scored_negative. A control drift, incomplete implementation or spent attempt is an implementation_failure. Resource holds are reported separately. A successful full screen earns review only. All outcomes preserve the earlier failures and confer no service, unseen or release eligibility.

## Offline tests

From the project root, run

~~~sh
python3 -I -B -S Research/ProjectFitTrial/test_study.py -v
~~~

Tests use isolated synthetic prerequisite and process records, both prefill orders and published controls. The artificial records are never eligible for registration. The coordinator must supply the independently recorded external plan and result pins from an actual [FitOperand](../ProjectFitOperand/README.md) replay. Never derive the parent pins from an untrusted candidate data directory. No local digest can certify physical execution on its own.

## Coordinator runbook

Use separate new private directories S, WORK and DATA, the pinned Release objects at XCODE, the registered tokenizer TOKENIZER and the existing Python environment with tokenizers as PY. Set OP_DATA, OP_PIN and OP_SHA to the separate three-file operand export, plan pin and evidence digest. All four subcommands replay that prerequisite. Only its measured prefill order is accepted.

~~~sh
umask 077
R=Research/ProjectFitTrial
SRC=Research/ProjectFitRead
python3 -I -B -S "$SRC/stage.py" --source ../qwen-prefill --out "$S"
~~~

Require stage SHA-256 fb5360e03e0f38f6523e64d2d6497bc979ffc0db5ecc66a757efd1f865a7a2b8. Build in the approved exclusive queue. Register before measurement and record the printed plan PIN externally.

~~~sh
bash "$S/build.sh" "$XCODE"
python3 -I -B -S "$SRC/stage.py" --source ../qwen-prefill --out "$S" --check
"$PY" -I -B "$R/study.py" init "$WORK" --operand "$OP_DATA" "$OP_PIN" "$OP_SHA" --tokenizer "$TOKENIZER" --cli "$S/oscilla"
~~~

Use one approved exclusive acquisition per index I. Initially run only 0, 1 and 2, inspecting each result and reviewing the first triplet before considering further runs. The supervisor supplies OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER set to 1 and the pinned OSCILLA_MODEL_DIR. The selectors OS_FIT_MODE and OS_FIT_PREFILL come from the registration and operand replay. Never retry a started ordinal.

~~~sh
"$PY" -I -B "$R/study.py" run "$WORK" --operand "$OP_DATA" "$OP_PIN" "$OP_SHA" --pin "$PIN" --index "$I" --cli "$S/oscilla"
"$PY" -I -B "$R/study.py" replay "$WORK" --operand "$OP_DATA" "$OP_PIN" "$OP_SHA" --pin "$PIN" --tokenizer "$TOKENIZER" --partial
~~~

Seal a complete series or the first terminal failure. Preserve the resulting evidence_sha256 as SHA and the separate operand data and pins. A terminal failure returns exit code 1 even after a successful seal. A clean partial series cannot seal.

~~~sh
"$PY" -I -B "$R/study.py" seal "$WORK" --operand "$OP_DATA" "$OP_PIN" "$OP_SHA" --pin "$PIN" --tokenizer "$TOKENIZER" --out "$DATA"
"$PY" -I -B "$R/study.py" replay "$DATA" --operand "$OP_DATA" "$OP_PIN" "$OP_SHA" --pin "$PIN" --tokenizer "$TOKENIZER" --evidence "$SHA"
~~~

The Python entry point is Study(tokenizer_path, (operand_path, operand_pin, operand_sha)).replay(data_path, pin, evidence) from study.py loaded with runpy.run_path. Use pathlib paths. Read verdict, first_failure, cases, triplets, pending and strict_gate. The latter uses the existing [recovery criteria](../ProjectRecoveryCriteria/README.md). For review, preserve FitRead, FitOperand, LayerHistory, RecoveryCriteria and their pinned portable dependencies, including the published precision, k32-02, c-smoke-32704-01, sharedk32-32704-01, order-01, choice-01 and early-02 packages. Replay also needs the pinned tokenizer and matching /usr/share/dict/web2. It uses no private build, executable or model weights.

The ordinary packed cache plus chat reserve costs 1,686.25 MiB. All modes add 32,768 bytes of native witness storage. Shadow and fit check 41,859,840 groups in 640 writes and 4,480 guarded buffers. The maximum reported allocation across the seven simultaneous buffers must be 6,021,120 to 8,388,608 bytes. This excludes allocator overhead and graph or host temporaries. The collector requires AC, no swap-outs, GPU busy at most 15% before launch, over 10 GiB free, a 360-second timeout, two or more samples, at most 1.5 seconds between observations, and only a confirmed terminal poll miss. Sampled, resident, process footprint and MLX peaks must each be below 12 GiB.
