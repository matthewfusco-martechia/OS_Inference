# Conditional feedback on one scored logbook

This probe asks whether feeding back the opening or entire penultimate field changes a later stop proposal in the sham order. It never changes a prompt or a weight. Both interventions supply digits from the original order's authenticated greedy output. They receive **no answer, latency, release or unseen credit**. Stopping and failed outcomes remain visible. No trial result is supplied with this code.

The fixed [offline specification](../ProjectMissAttribution/README.md) is `886f55be0dbf5d6f9fb43763e0e75af01957314712cabeaf71a66b2ca633d592`. Indexing starts at zero.

| Index | Fresh K32/V64 question | Feedback |
| --- | --- | --- |
| 0 | Original | All free proposals |
| 1 | Sham | All free proposals |
| 2 | Sham | Use original's two IDs at 42 and 43 |
| 3 | Sham | Use original's six IDs at 42 through 47 |

Both controls must match all 64 prior predictions and the active cache digests at 32,704 and 32,767 rows. The native decoder runs 63 synchronous limit-two calls after MLX proposes the first ID. Each call echoes one consumed input, proposes the next ID and advances its cursor by one. The three modified Swift files leave native arithmetic intact. The observer hashes all 240 active planes before and after decode and checks the original prompt region again. It preserves every proposal independently of what is consumed. The 64-ID cap includes forced material beyond a first stop. A failure in these checks blocks all later jobs.

## Reproduction

Portable tests use the public controls and synthetic observations, including mock failures. No tokenizer, source checkout, compiler or GPU is needed for tests.

```sh
R=Research/ProjectMissTrial
python3 -I -B -S "$R/test_study.py" -v
```

**Coordinator only, subject to a separate decision.** Every real command first requires a full, successful eight-command MatchedHistory replay with the original K32-02 parent. Its K32 logbook proposals must match the first 49 prior IDs, including the actual stop at 48. Use the authenticated MatchedHistory raw export as M with its independent PLAN and STAMP. T is the original registered tokenizer path and PY is the existing Python environment with tokenizers. Public order-01, choice-01 and their dependency chains must be present. Only the two question files above are authorized for the child.

Use fresh private paths SLOT under `.build`, D for the trial and OUT outside D for the redacted export. Use the matching project-release Xcode dependencies for XCODE. The source generator reads the exact registered MatchedHistory K32 source and upstream stock blobs. The source digest must be retained from the gated stage before building. Actual source materialization and compilation have not been exercised by the offline checks.

```sh
export TOKENIZERS_PARALLELISM=false
parents=(--matched "$M" "$PLAN" "$STAMP" --tokenizer "$T")
"$PY" -I -B "$R/study.py" stage "$SLOT" "${parents[@]}"
# Save the printed source SHA-256 independently as SOURCE.
bash "$SLOT/build.sh" "$XCODE"
common=("${parents[@]}" --source "$SOURCE")
"$PY" -I -B "$R/study.py" init "$D" "${common[@]}" --k32 "$SLOT/oscilla"
# Record the plan SHA-256 as PIN outside D before any attempt.
```

The isolated build must pass the exact 20 Release object comparison. Each run checks the executable, source recipe and payload, signed ten-file checkpoint and original machine, offline flags, AC power, zero swap-outs, more than 10 GiB free, GPU busy at most 15% before launch, a 360 s timeout and process counters and sampled resident estimate below 12 GiB. The original sampling rules include at most 1.5 s between observations and a confirmed exit for any missing terminal poll. Every started attempt consumes its index including a failed preflight. Never repeat or skip an index. Under the coordinator’s exclusive lock with OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER set to 1 and OSCILLA_MODEL_DIR set, run just the next approved I.

```sh
"$PY" -I -B "$R/study.py" run "$D" "${common[@]}" --k32 "$SLOT/oscilla" --pin "$PIN" --index "$I"
```

Seal to a new export. For a stopped experiment pass `--partial` to both commands. A failed replay exits 1 after writing its JSON report. An unfinished clean prefix cannot seal. Retain SHA from the seal's `evidence_sha256` outside the export. Replay needs no executable, original Git objects or checkpoint weights.

```sh
"$PY" -I -B "$R/study.py" seal "$D" "${common[@]}" --pin "$PIN" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" "${common[@]}" --pin "$PIN" --evidence "$SHA"
```

For an offline catalog adapter, load `study.py` by its approved hash and call `Study(tokenizer,(M,PLAN,STAMP),SOURCE).replay(Path(OUT),PIN,partial=stopped,evidence=SHA)`. The evidence digest covers the raw redacted files. The replay checks their plan, exact attempt sequence, result and process chain, terminal state, echo digests and active planes.

## Reading a future report

* Both interventions must agree with sham through proposal 42 and with each other through 44. The first differing input at j can affect only proposal j+1 or later. If the entire feedback streams agree, so must all predictions and final planes.
* `result.conditional` distinguishes raw first-stop proposals, position 48 and the consumed history before it. An earlier stop censors position 48 even if the supplied window replaced it. Unexpected digits or separators leave the condition unfulfilled. For length two, `free_remaining_birch_digits` measures only the four unsupplied digits.
* `free_elm_and_stop` requires the exact archived Elm suffix and stop ID after a correct consumed prefix. `exact_elm_then_stop_class` allows either registered stop at 55. Only a space at 48 followed by the full correct suffix would show conditional completion on this history. Earlier wrong proposals remain in the raw export. A correct conditional suffix provides no evidence of spontaneous repair.
* A failed or partial replay withholds the contrast. The procedure does not identify a mechanism within the model or support any speed comparison. The repeated synchronous calls can differ from ordinary generation, which is why both exact fresh controls are mandatory.
