# One layer of BF16 prompt history

This is an opt-in, unassisted 32K correctness experiment. It asks whether avoiding the rounding of **earlier prompt chunks during prefill** helps the existing K32/V64 reader on the three known question orders. The already scored second dictionary goes first because it was sensitive to changing precision. There are four questions on two documents. None are new generalization evidence.

| Indices | Source | Reference and rounded scores required | BF16 requirement |
| --- | --- | --- | --- |
| 0–2 | K32-02 job 06, second dictionary | 8/8, stop at 55 | Retain exact and stopped |
| 3–5 | order-01 job 05, sham | 6/8, stop at 48 | Retain correct fields and recover Birch and Elm |
| 6–8 | order-01 job 01, original | 7/8, stop at 48 | Retain all seven and recover Elm |
| 9–11 | order-01 job 02, exchange | 8/8, stop at 55 | Retain exact and stopped |

The source file name `held_out_dictionary` is historical. It belongs to the completed K32-02 screen. The probe allows exactly these four file hashes. No protected or confirmation prompts enter this experiment.

## Arithmetic and gates

Each triplet runs three new processes of one binary. The reference uses the original K32 prefill. The rounded control changes traversal to layer-major and still uses ordinary dequantized earlier K/V with current BF16 rows. Both must reproduce all 64 archived IDs including those after the first stop. Within each triplet the two controls must also agree on every active plane, 40 × 6 after the prompt and again after 63 generated IDs have entered the cache. Each process rechecks that the prompt prefix survives decode. Historical ID-only records cannot attest to historical cache contents.

Only then can BF16 read the current layer's unrounded K and V from earlier prompt chunks. Layers 0–38 consume one causal query span at a time. The 16 spans cover 15 × 2,044 + 2,043 = 32,703 tokens. Layer 39 still writes packed K/V for every span. The ordinary reader processes the remaining singleton input, logits and decode with unchanged packed history. All three arms retain the same K32/V64 cache layout. There is no replay of answers, history injection, persistent storage, private sharing, changed stop rule or fallback to another prompt.

The witness counts unequal BF16 words entering each of 585 attention calls, separately for K and V, against the same layer's rounded inputs. The denominator per operand is 9,795,502,080 repeated prior word visits. Current rows must be unchanged. At the first affected boundary the control and candidate must agree on query, raw and rounded operand hashes, select the stipulated operands, and yield different attention outputs. Layer zero prompt planes must remain identical. Deeper state must change. This contrast combines K and V and does not distinguish their separate effects.

All arms emit 64 greedy predictions. The unchanged scorer takes only the visible prefix through the first ordinary stop. Indices are zero-based. A known miss passes its control only by exact reproduction. For the changed arm require exact plain eight-code output, the same stop token at 55, and no loss of original score slots, raw slots or code presence. Preserve the first 42 / 48 correct IDs on sham / original and the first 56 IDs including the stop on the two exact controls. The full forced trajectories, callback times, first difference, losses and failed cases remain available. Callbacks include audit work. No natural-run latency, speed, release or confirmation eligibility follows.

The KV ledger charges 1,643,642,880 packed bytes and 124,518,400 reserve bytes. The largest live one-layer history has 133,951,488 logical bytes. The hybrid budget allows four full-pitch BF16 buffers plus two layers of packed update workspace, yielding 2,403,991,552 bytes (2,292.625 MiB) against 2,560 MiB. This is a logical allowance. The model, hidden states, activation buffers, comparison kernels and allocator behavior affect actual footprint. The sample estimate, process footprint high-water, resident snapshot and MLX peak each must be strictly below 12 GiB. Polls can miss transients. Any swap-out, disallowed sample gap, power failure or integrity error stops the series. A final confirmed exit poll is disclosed separately.

## Reproduction

From the repository root, the portable tests require only Python 3.11+ and the pinned public scripts and evidence. Add `--source ../qwen-prefill` to compose the source in memory without invoking a compiler. The sibling must contain the original eleven files and the pinned M5Unified.swift. The generated stage SHA-256 is `96f0d07efe72b659a9cf701a8d787b5f809e600032b4c003e06d3f65c84c0c6b`.

```sh
R=Research/ProjectLayerHistory
python3 -I -B -S "$R/test_study.py" --source ../qwen-prefill -v
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill
```

The first tokenizer preflight caught a different set of filler words at the same eight record offsets. The reconstruction now uses the exact second dictionary window from the original study and requires the original input digest. The correction precedes all device attempts. Run the command below with the registered tokenizer to check every prompt and anchor before staging.

```sh
"$PY" -I -B "$R/test_study.py" --source ../qwen-prefill --tokenizer "$TOKENIZER"
```

The coordinator uses a new absolute private stage under `.build`, existing pinned Release objects at `XCODE`, and new WORK and DATA directories. Build only in the isolated stage. Verify the displayed stage hash before compiling. PY denotes the existing interpreter with tokenizers, and TOKENIZER the registered tokenizer.json. The dictionary requires the matching system `/usr/share/dict/web2`. Offline replay needs the tokenizer, system dictionary, public K32-02 and order-01 packages and pinned helpers. It needs no binary, accelerator or model weights.

```sh
umask 077
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$S"
bash "$LOCK" bash "$S/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$S" --check
"$PY" -I -B "$R/study.py" init "$WORK" --cli "$S/oscilla" --tokenizer "$TOKENIZER"
```

Record the printed PIN externally before launch. Only the coordinator may run a single ordinal I (0 through 11) under the existing exclusive queue with its three guards `OS_CORE_QUEUE=1`, `OS_LOCAL_M5_QUEUE=1`, `OS_REQUIRE_POWER=1` and the pinned `OSCILLA_MODEL_DIR`. The command sets the arm internally. Each process requires AC power, zero swap-outs, GPU load ≤15% at preflight, more than 10 GiB free, all ten checkpoint hashes, and the original 20 linked object hashes. Never retry a started index. Stop at the first failure.

```sh
"$PY" -I -B "$R/study.py" run "$WORK" --pin "$PIN" --cli "$S/oscilla" --index "$I"
"$PY" -I -B "$R/study.py" replay "$WORK" --pin "$PIN" --tokenizer "$TOKENIZER" --partial
"$PY" -I -B "$R/study.py" seal "$WORK" --pin "$PIN" --tokenizer "$TOKENIZER" --out "$DATA"
"$PY" -I -B "$R/study.py" replay "$DATA" --pin "$PIN" --tokenizer "$TOKENIZER" --evidence "$SHA"
```

Seal a complete series or terminal failure. Record the exported `evidence_sha256` as SHA. A stopped series returns JSON and exit 1, including on seal and replay. An unused suffix appears in `pending`. Attempt-only interruptions remain spent. Malformed records fail verification. The package excludes raw input IDs, decoded text, process output and private paths.

The catalog can call `runpy.run_path(str(script.resolve()))["Study"](tokenizer).replay(data,pin,sha)` with Path arguments for tokenizer and data. Inspect `stage`, `first_failure`, `cases`, `triplets`, `pending` and `complete`. The first two rows of each triplet are matched controls. Keep original scores and changed-arm outcomes separate.
