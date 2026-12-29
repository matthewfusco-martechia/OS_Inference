# Fresh K16/V64 trial

This is a **single-build accuracy diagnostic** over two already scored documents. It has no authority to change the original scores, qualify unseen inputs, promote a runtime or establish a speed claim. The [source experiment](../ProjectRecallRepair/README.md) describes the arithmetic and the synthetic counterexamples. The commands below register a maximum of 12 fresh processes on the coordinator’s existing supervised queue.

## Fixed comparisons

Each row runs stock K32/V64, shadow with duplicated K32 coefficients in the new physical layout, then split K16/V64. The three orders share one logbook. The historical label `held_out_dictionary` is K32-02 job 06, the already scored second dictionary. Only these four input hashes are accepted.

| Indices | Question | Existing K32 result | Required split behavior |
|---|---|---|---|
| 0–2 | Original | 7/8, stop at 48 | Preserve predictions 0–47 and restore the last field |
| 3–5 | Exchange | 8/8, stop at 55 | Preserve the exact answer and stop |
| 6–8 | Sham | 6/8, stop at 48 | Keep 0–41, recover Birch and Elm |
| 9–11 | Second dictionary | 8/8, stop at 55 | Preserve the exact answer and stop |

All predictions are free greedy decisions. Each launch emits 64 IDs for control comparison, even after the first ordinary stop. The original score ends at that stop. All four split replies require every field in order, exact wording under the original rules and stop ID 151645 at zero-based index 55. The independent decimal audit checks literal positions and complete six-digit codes anywhere, and blocks credit for a discrepancy or unsupported grammar. Stock and shadow must reproduce **all 64** archived IDs, including any historical errors and the forced tail.

The stock prefill and final cache roots must match the historical roots on all three orders. The dictionary has historical IDs only. Each new stock run supplies the reference for its shadow. Replay checks both hash domains, the post-decode prompt prefix, all 240 planes per snapshot in the shadow’s canonical K32 projection, sampled operands and all 63 decode commands. Split needs changed K operands and invariant layer-zero prompt V. Sample checks cover selected operands only.

## CPU tests

From the project root, use standard Python 3.10 or later. The second command adds a source-only inventory test against the original sibling. Neither command launches the reader.

```sh
T=Research/ProjectRecallTrial
python3 -I -B -S "$T/test_study.py" -v
python3 -I -B -S "$T/test_study.py" --source ../qwen-prefill -v
```

## Coordinator procedure

Use a fresh private stage, registration directory and export destination. Set `PY` to the existing Python with the pinned tokenizer package, `OSCILLA_MODEL_DIR` to the authorized Qwen3-14B-4bit-128K checkpoint and `TOK` to its tokenizer.json. Keep all study definitions, the original published synthetic evidence and the same web2 dictionary available. Use the Release object set from project-release. Check the dry stage against `6bd89c3814132cede158e316c116beeb07aa60bf9e172867b392e44124045438`.

```sh
R=Research/ProjectRecallRepair
T=Research/ProjectRecallTrial
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$SLOT"
bash "$SLOT/build.sh" ../project-release/Apps/BaselineBench/.build/xcode
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$SLOT" --check
"$PY" -I -B "$T/study.py" init "$DATA" --cli "$SLOT/oscilla" --tokenizer "$TOK"
```

Record the printed SHA-256 as `PIN` outside the registration before running. Init replays the original order study, the relevant K32-02 controls and published independent score and state anchors. It binds one executable, the frozen source inventory, 20 linked objects and the ten-file checkpoint identity. The inherited binary slot is called `k32`. Read `mode` and `key_group` for the actual comparison.

Inside the authorized queue, select one index `I` starting at 0. The coordinator supplies OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER, each set to 1. The runner checks those flags and relies on the coordinator for actual mutual exclusion. It supplies the mode and offline flags to the fresh child. A consumed attempt cannot be repeated. Check the reply before moving to the next index.

```sh
"$PY" -I -B "$T/study.py" run "$DATA" --pin "$PIN" --index "$I" --cli "$SLOT/oscilla"
"$PY" -I -B "$T/study.py" replay "$DATA" --pin "$PIN" --tokenizer "$TOK" --partial
```

Stop on the first loss, invalid receipt, interrupted attempt or resource hold. A started failure is terminal. Seal either that prefix or the complete study, and record `evidence_sha256` independently as `EVIDENCE`. Reports for failed studies exit 1 even when successfully sealed and replayed. A clean unfinished prefix cannot seal. Torn or malformed chains fail verification.

```sh
"$PY" -I -B "$T/study.py" seal "$DATA" --out "$OUT" --pin "$PIN" --tokenizer "$TOK"
"$PY" -I -B "$T/study.py" replay "$OUT" --evidence "$EVIDENCE" --pin "$PIN" --tokenizer "$TOK"
```

Portable replay needs the matching tokenizer, dictionary, pinned Python helpers and completed public evidence. It reconstructs redacted prompt IDs and decoded text locally to verify the original output digest. The export omits those fields’ values, filesystem paths, stderr, checkpoint and executable.

## Reading the result

Use `Study(Path(tokenizer)).replay(Path(folder),pin,evidence)` from `study.py`. Inspect `cases`, `triplets`, `first_failure`, `pending` and `status`. Each scored response retains the original per-slot result, losses, gains and the first differing ID both with and without the forced tail. The first failure closes the registration. `orders_passed` covers indices 0–8 only. A later dictionary miss keeps that fact visible and vetoes the candidate. `dictionary_passed` and `complete` require all 12 checks.

The 2,560 MiB KV provision includes mapped cache, 2,560 reserve rows and an explicit workspace allowance. It totals 2,028.69 MiB for stock, 2,522.42 MiB for shadow and 2,520.36 MiB for split. Actual allocator lifetimes may differ. Enforce observed resident, footprint, MLX and sampled peaks below 12 GiB, AC, zero swap-outs, preflight GPU at most 15%, over 10 GiB free, a 360-second timeout and at least two samples no more than 1.5 seconds apart including endpoints. Confirmed exit-only poll misses are reported separately. Short unsampled peaks remain possible. The callback and process clocks include instrumentation and forced work.
