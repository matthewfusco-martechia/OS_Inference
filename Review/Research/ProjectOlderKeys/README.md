# Older prompt keys during K32 decode

This opt-in correctness test asks whether more accurate reads of older prompt keys can recover both missed fields on one **already scored** 32,704-ID question. Only order-01 job 05 (sham) is permitted. All eight public records precede row 32,640. The order-01 response gets six fields right, substitutes Elm for Birch at position seven, then stops at index 48. The early-02 final-key intervention changed 234 final cache planes while preserving all 64 predictions. This rules out a visible gain for that particular intervention on this question. It does not identify which attention operands explain the miss.

Registration requires external seals for the exact early-02 negative and its separately evaluated final-value follow-up. Both must replay as complete sham triplets with intact controls and a failed Birch recovery. Any missing parent, physical failure, successful recovery or unrelated trajectory blocks registration. No positive or negative value result is assumed here.

## Fixed contrast

All three jobs use one binary, K32/V64 affine4, the same prompt, all 64 greedy IDs, and no supplied answer, retry, session sharing or prompt reuse.

| Index | Mode | Requirement |
| --- | --- | --- |
| 0 | reference | Ordinary reads. Reproduce all 64 order-01 IDs and every active prompt and final plane of both choice-01 controls. |
| 1 | shadow | Capture the sidecar and sample both operands. Consume ordinary packed keys. Match reference IDs and all three state hashes. |
| 2 | bf16 | Use original pre-pack, post-RoPE BF16 keys in the selected region during native decode. Match the shadow's full sidecar and normalized sample digests, plus exact prefill state. |

The only changed attention operands are K for prompt rows [0, 32640), all eight KV heads, at the six zero-based layer midpoints 3, 10, 16, 23, 30 and 36. The final 64 prompt keys, generated rows, other layers, all values and ordinary packed writes keep their original paths. The reference and unselected layers use the unchanged GQA5 kernel. The selected layers explicitly use its usual unpacker outside the interval. Unsupported layout, capture or dispatch fails the attempt. There is no silent retry. This tests decode reads of a spatially broad region. It does not alter prefill attention as in LayerHistory, switch the stored group size as in KeyRegions, or isolate individual source records.

Each of 63 native decode steps includes 1,024 independently checked channels per selected layer. One channel comes from each 255-row stripe and head. The shader reports offset and mode, original BF16, ordinary affine4 and the actual key component passed to the dot product. The host independently reads the captured word and unpacks the corresponding code, scale and bias from the original cache. It verifies selection, compares finite values and reports the unequal sample count for every layer and step. **387,072** total samples cover every selected layer and step. Every group of 1,024 must contain a real difference. Only counts and digests leave the host. This is a sampled source-level operand check, with no instruction-level or unsampled-value guarantee.

The visible score ends at the first ordinary stop. The unchanged scorer, exact format, raw slots, anywhere retention, first difference, post-stop predictions and failures stay separate. Credit requires identical IDs 0–41, first divergence at 42, recovery of Birch and Elm in place, eight exact plain fields, no earlier loss, and the same ordinary stop ID at index 55. The first proposal comes from prefill. Native step 41 consumes index 41 and proposes 42. A retrospective snapshot of 32,746 active rows from the final live state excludes the later 21 consumed IDs. It must show a change downstream of layer 3 while preserving the first 24 planes. Any changed cut plane must also differ in the full final snapshot. A changed earlier ID makes this comparison history-confounded. A corrected digit at 42 changes the history by 48, so it cannot independently explain a later stop decision. The cut is a prefix of the final cache, not a synchronized recording of intermediate bytes.

Only a full pass permits consideration of a separately reviewed follow-up protecting the already-scored second dictionary and the original and exchange questions. One triplet cannot authorize any unseen task, production setting, timing or generalization claim.

## Memory and cost

| Charge | MiB |
| --- | ---: |
| 33,792 rows of ordinary packed capacity, 48,640 bytes each | 1,567.5 |
| 2,560-row chat reserve even for this isolated prompt | 118.75 |
| Six complete original key regions | 382.5 |
| 387,072 four-word witnesses | 5.90625 |
| Two temporary chunk copies, each rounded up to 16 KiB pages | 8 |
| Reference allowance for two full-pitch dense buffers and two packed update layers | 342.375 |
| Additional allocator contingency | 64 |
| **Total charge against 2,560 MiB** | **2,489.03125** |

An anonymous mapping holds the 401,080,320 key bytes and 6,193,152 witness bytes in two page-aligned ranges borrowed directly by Metal. Capture makes 96 synchronous chunk copies, retaining no MLX input views. A rise above 64 MiB in MLX active bytes at the end of prepare versus reference holds the result. The allowances are conservative estimates. The KV ledger does not cap hidden activations, runtime allocator overhead, model memory or every transient. Independent sampled resident estimates, resident snapshot, process footprint peak and reported MLX peak must each be below 12 GiB. Never add the counters. Polls may miss short peaks.

The selected key region is 119.53125 MiB in ordinary affine4 and 382.5 MiB in BF16. A single logical traversal per step therefore adds 262.96875 MiB or about 16.18 GiB across 63 steps before audit work. This is arithmetic on tensor shapes, not measured traffic. Capture, hashing and instrumentation may substantially affect clocks.

## CPU reproduction

Run from the repository root with Python 3.11+ and the pinned public research dependencies, order-01 and choice-01 archives. Synthetic tests write only temporary records inside this directory. The optional source check also requires the eleven original pinned files in the sibling checkout. It invokes no compiler or model.

~~~sh
R=Research/ProjectOlderKeys
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --source ../qwen-prefill -v
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill
~~~

Expected stage SHA-256 is 1c6217d17e00c4378c6d0b88bf14ec1c3b569c36627be538e4d2e9ec5214f25f. CPU replay verifies commitments and explicit metadata. It cannot rederive underlying tensor hashes without the measured process.

## Conditional coordinator commands

Use only after both negative studies are independently verified and reviewed. Supply the separate value data directory VD and external plan and evidence hashes VP and VH. Set B to a fresh private stage under .build, D and OUT to new separate directories, XCODE to the same pinned Release dependencies, PY to the offline Python with tokenizers 0.22.2, TOK to the pinned tokenizer.json. Only supervised collection needs the 128K checkpoint in OSCILLA_MODEL_DIR. Keep the existing exclusive AC queue and OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER set to 1. Study registration also replays the two parent studies against the published K32-02 and order controls.

~~~sh
R=Research/ProjectOlderKeys
KD=docs/prefill/project-cycle2/evidence/early-02/data
KP=06a809da452779c3ffbb7f5fadbcc38b0ac86d25580d8f93f5b2c50b28690855
KH=8d4d6c654c708949282d1c01d75f866c804abeb15457ef2d8a85f0a5c0f07fca
parents=(--keys "$KD" "$KP" "$KH" --values "$VD" "$VP" "$VH")
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$B"
bash "$B/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill --out "$B" --check
"$PY" -I -B "$R/study.py" init "$D" "${parents[@]}" --cli "$B/oscilla" --tokenizer "$TOK"
~~~

Record the printed PIN externally before the first process. Use the next command separately for I equal to 0, 1 and 2 in that order. Review every result before advancing. Preflight enforces the original checkpoint, linked objects, stage, executable, free space, AC and GPU load at most 15 percent. No CPU idle threshold applies. An attempted slot is spent even on interruption. Integrity errors, resource limits, swaps, excess polling gaps or changed controls halt the chain. Only a confirmed final exit miss is allowed.

~~~sh
"$PY" -I -B "$R/study.py" run "$D" "${parents[@]}" --cli "$B/oscilla" --pin "$PIN" --index "$I"
"$PY" -I -B "$R/study.py" replay "$D" "${parents[@]}" --pin "$PIN" --tokenizer "$TOK" --partial
"$PY" -I -B "$R/study.py" seal "$D" "${parents[@]}" --pin "$PIN" --tokenizer "$TOK" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" "${parents[@]}" --pin "$PIN" --tokenizer "$TOK" --evidence "$SHA"
~~~

Seal a complete triplet or a terminal failure. Retain its evidence_sha256 as SHA independently. A failed outcome prints its report and exits nonzero even when successfully exported. Portable replay needs only the study code, tokenizer, public dependencies and the sealed data with their external pins. The callable API is Study(tokenizer, (KD,KP,KH), (VD,VP,VH)).replay(folder, pin, evidence). Use Path objects for tokenizer and folder. No model, stage directory or binary is needed to replay.
