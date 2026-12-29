# Earlier values on the frozen logbook order

Can BF16 values from earlier prefill chunks restore **both** missing positions on the already scored `order-01` sham? This is one question with three fresh processes. The original answer gave Elm where Birch belonged and stopped at zero-based index 48 with six of eight positions correct. The frozen baseline, earlier dictionary failure and all existing decisions remain in place.

The history-split executable accepts only the dictionary. This stage changes only its `Command.swift` prompt hash and mode allowlist. The same K32/V64 reader, cache writes, current chunk, singleton, greedy decoder and 64-ID cap are used throughout. Nothing supplies an answer or continuation.

| Index | Mode | Required observation |
|---|---|---|
| 0 | reference | All 64 K32 IDs from `order-01` and the two 240-plane snapshots from the independent `choice-01` controls |
| 1 | rounded | Layer-major shadow, same IDs and both snapshots, zero changed K and V inputs |
| 2 | value | At all 585 historical prefill calls, use rounded K and the current layer's original pre-pack BF16 V for earlier chunks. Keep all 42 correct opening IDs, then complete Birch, one space, Elm and stop ID 151645 at 55. Require the original strict score and all eight raw slots |

The input witness compares the selected tensors on each call. It requires nonzero V differences, zero K selection differences and unchanged current rows. At layer zero's first boundary the query and raw and rounded operands must match the shadow and the attention output must change. Later projections can change with the hidden state. The 9,795,502,080 word visits per operand include repeated reads. There is no decode sidecar or shared state. The final active prefix must still match its own prefill. Every changed prefill plane must remain different in the final slice. Only visible fields before the first stop count.

## Offline checks

Run from the research root. The source check adds an in-memory reconstruction from the approved source sibling.

```sh
R=Research/ProjectEarlierValue
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --source ../qwen-prefill -v
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill
```

Expected stage SHA-256 is `a6104b60ae4f84afde186b0f9a2ef644585954b2e5f4c313ac00f36bd2ec9ef9`. The three actions above require no model, tokenizer, build, launch or local captures.

## Coordinator only

Set VALUE to the sealed dictionary value data directory, PY and TOKENIZER to the original offline Python and tokenizer, XCODE to the same project-release products tree, and LOCK to the approved supervisor. Use absolute fresh private SLOT, WORK and OUT directories. SLOT must be under a separate private .build tree. Each action replays the pins below and the public `lh-01`, `order-01`, `choice-01` and `k32-02` controls as applicable. The tokenizer and matching system dictionary are needed for raw replay. The V-only predecessor must retain all 64 IDs and 8/8 strict, with its measured operand and active-state contrasts.

```sh
umask 077
VP=e41e34dfe2bc6681521f5e77831eeb7a7644a864cf359db480c662247df17a23
VE=00cbe00f3309af49c094f8172f1b32be53af967825ada84d3b21294dbe116db4
earlier_value() {
  "$PY" -I -B "$R/study.py" "$@" --value "$VALUE" "$VP" "$VE" --tokenizer "$TOKENIZER"
}
earlier_value stage "$SLOT" --source ../qwen-prefill
bash "$LOCK" bash "$SLOT/build.sh" "$XCODE"
earlier_value stage "$SLOT" --source ../qwen-prefill --check
earlier_value init "$WORK" --cli "$SLOT/oscilla"
```

Record the printed plan SHA-256 independently as PIN. Manually select one I at a time in order 0, 1, 2. The supervisor supplies OSCILLA_MODEL_DIR, OS_REQUIRE_POWER=1, OS_CORE_QUEUE=1 and OS_LOCAL_M5_QUEUE=1. Leave OS_LAYER_HISTORY unset.

```sh
bash "$LOCK" "$PY" -I -B "$R/study.py" run "$WORK" --value "$VALUE" "$VP" "$VE" --cli "$SLOT/oscilla" --pin "$PIN" --index "$I"
earlier_value replay "$WORK" --pin "$PIN" --partial
```

Stop at the first problem. Never repeat a started job. The 2,560 MiB KV allowance includes a 2,560-row reserve and the shadow and candidate charge 2,403,991,552 bytes including workspace. The separate process and MLX ceilings are strictly below 12 GiB. Keep AC, no swap-outs, GPU at most 15% before launch, 10 GiB free, original host and checkpoint, the original 20 Release objects and polling guards.

Seal once after success or terminal failure. Record evidence_sha256 independently as STAMP. A recorded failure prints its report and exits 1, including on seal and replay. An unfinished clean prefix cannot seal. Corruption rejects replay.

```sh
earlier_value seal "$WORK" --pin "$PIN" --out "$OUT"
earlier_value replay "$OUT" --pin "$PIN" --evidence "$STAMP"
```

The catalog calls `study.py` via `replay(folder,pin,stamp,tokenizer,(value_data,VP,VE),stopped)` with paths and an explicit Boolean. It verifies raw records without an executable, model weights or native checkout. Inspect `first_failure`, `pending`, `cases` and `decision.status`. A valid answer loss is `scored_failure`, a safety or control hold is `unverified`, and `recovered_both` only describes this single seen question. There is no timing, assisted, confirmation or deployment credit.
