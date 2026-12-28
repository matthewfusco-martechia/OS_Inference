# Conditional next IDs under matched answer histories

This is a research diagnostic on the four previously seen replies with gains
in [K32-02](../ProjectAnswerHistory/README.md). It asks how G64 and K32/V64
choose the next ID when both receive the **correct preceding answer IDs**.
An evaluator supplies correct digits and spaces even when the model would have
emitted something else or stopped. No complete generated reply or accuracy
comparison comes from these proposals. The earlier unassisted scores, timing
decisions and reserved inputs remain unchanged.

## What is measured

1. Reconstruct the pinned K32-02 inputs and outputs and independently derive
   each ordered answer from the synthetic source fields or station generator.
   Verify one ID per decimal digit and ASCII space. Hash the resulting 27 or
   55 IDs without a terminal token. These four hashes are bound to their prompt
   files and verified by both the processor and the probe. No prediction is
   used to compose the supplied prefix.
2. Prefill the original 32,704 IDs once per fresh process. Record the actual MLX
   first greedy prediction at index 0, before supplying any answer ID.
3. In step i, supply only the registered answer ID i to the native decoder,
   with the consumed context ending at i−1. Record its next greedy prediction at
   index i+1. There are 27 or 55 native steps, hence 28 or 56 predictions. The
   final prediction tests stopping after the complete supplied list.
4. Compare each raw proposal stream to the same profile's earlier 64 IDs
   through and including its first incorrect token. If originally correct,
   require equality through the actual stop ID. Failure stops the study.
   Beyond the first correction the model is on a different trajectory and
   exact agreement with that earlier stream is neither expected nor required.

The stage modifies only the session, prompt-reader callback and one-shot CLI
in temporary source copies. It preserves both earlier prefill implementations,
C++ decoders and Metal kernels. Every native call uses `osc_generate` with
limit 2. The first callback echoes the supplied ID. Exactly one GPU step consumes
it. The second callback carries the proposal, which has no cache row. The call
drains before returning. The probe checks both callbacks, the echoed history
digest and each native cursor with `osc_reusable`. It clears the cursor at the
end and offers no continuation. The original 64-token reservation keeps the
allocation unchanged. Cursor checks cannot independently establish cache
contents, and repeatedly draining the decoder may change its execution.

| Indices | Prompt | First profile | Second profile | Raw IDs required for G64 / K32 |
|---|---|---|---|---|
| 0, 1 | archive_dictionary | K32 | G64 | 5 / 56 |
| 2, 3 | archive_logbook | G64 | K32 | 1 / 49 |
| 4, 5 | agent_a | G64 | K32 | 5 / 28 |
| 6, 7 | chat | K32 | G64 | 1 / 28 |

In the logbook K32 originally stopped instead of emitting a space at index 48.
That stop must still occur. The probe then supplies the space, asks for the first
digit of the eighth field, and supplies the correct digit after each prediction.
A correct response to the supplied space reveals a conditional preference.
Even six correct proposals cannot count as a field recovered without help.

## How to read the output

* `rows[].proposals` contains the model's choices only. No echoed ID is scored.
  `prior_first_error` is zero-based or null for an originally correct reply.
  Each mismatch identifies the field, digit ordinal or separator or final
  decision. Only 151643 and 151645 count as terminal stops. A stop at any
  earlier position is an error on that step. The two profiles can differ in
  which valid final stop they choose.
* `pairs[].by_role` separates first digits, later digits, spaces and terminal
  decisions. `both`, `neither`, `g64_only` and `k32_only` count choices matching
  the next required ID or stop class. `different` contains the raw differing
  proposal indices. `after_first_correction` applies the same breakdown strictly
  after the earliest wrong choice, to separate conditional evidence from the
  original divergence. This analysis gives no credit toward the original score.
* Disagreements under matched histories show that different prior generated IDs
  alone cannot explain those particular next-token choices. The first digit of
  each code has no supplied digit of that code before it, but all preceding
  records are already supplied. Later digits can benefit from their own prefix.
  This does not identify a position effect, isolate prefill from decode, explain
  a layer, or measure behavior on fresh questions. With one checked run per
  profile and input there is no claim about repeatability after intervention.
* A stopped study must retain its failed attempt. Sampled resident memory must
  stay below 12 GiB. AC power, zero swap-outs, clock continuity, complete
  sampling except verified final exits and absence of unrelated synthetic
  tickets are mandatory. Raw process duration supports sampling validation
  only. There is no model-speed comparison.

## Offline checks

Use the same Python environment and tokenizer as the archived screen.
Set OLD to its `data` folder. The stdlib-only tests use synthetic records.
The second command also runs a standalone Swift fixture, renders both source
sets in memory, checks Swift syntax and reconstructs the unassisted anchors.

```sh
R=Research/ProjectMatchedHistory
OLD=docs/prefill/project-cycle2/evidence/k32-02/data
OLDPIN=da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10
OLDSHA=ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S "$R/test_matched.py"
TOKENIZERS_PARALLELISM=false "$PY" -I -B "$R/test_matched.py" --stage --swift \
  --screen "$OLD" "$OLDPIN" "$OLDSHA" --tokenizer "$T"
```

## Queue owner

Use two new private stage paths below .build, a new D, the earlier Xcode
Release dependencies and the registered 128K checkpoint. The expected stage
digests are `a729120007cf6f2116bf4c8bc5994b769eedc1eb334b4b8b7d40d13cf9c12e08`
for G64 and `c6c7341120658e833b8cf2dac891ab6aa7957f43c0eca895c44b8440f7c624e1`
for K32.

```sh
python3 -I -B -S "$R/stage.py" g64 --out "$G"
python3 -I -B -S "$R/stage.py" k32 --out "$K"
bash "$G/build.sh" "$XCODE"
bash "$K/build.sh" "$XCODE"
"$PY" -I -B "$R/matched.py" init "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --tokenizer "$T" --g64 "$G/oscilla" --k32 "$K/oscilla"
```

Save the returned SHA-256 as PIN outside D before starting any trial. Under
the exclusive M5 lock, with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE both set to 1,
run once per I from 0 to 7. An attempt is consumed before launch. Never repeat
a started index. Each launch uses a temporary private prompt and teacher file.

```sh
"$PY" -I -B "$R/matched.py" run "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --g64 "$G/oscilla" --k32 "$K/oscilla" --index "$I"
```

## Seal and replay

Set OUT to a fresh folder outside D. Save the seal's evidence_sha256 as SHA
separately. For a stopped study append `--partial` on seal and replay.
A recorded failure exits 1 even when the partial export was written and
verified. An unfinished prefix without failure can be replayed but cannot seal.

```sh
"$PY" -I -B "$R/matched.py" seal "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T" --out "$OUT"
"$PY" -I -B "$R/matched.py" replay "$OUT" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T" --evidence "$SHA"
```

The export contains conditional prediction IDs, hashes and diagnostic
receipts, excluding prompt text, teacher files, weights, local paths and
decoded answers. Preserve the earlier K32-02 package in the same catalog.
Replay requires this directory and the [native-width replay dependencies](../ProjectNativeWidthCheck/README.md),
including width.py, the tokenizer and web2 dictionary. No build, device,
weight access or reserved panel is needed for replay.
