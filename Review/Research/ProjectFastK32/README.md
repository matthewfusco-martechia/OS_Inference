# Fresh 32K K32/V64 transfer on M5 Pro

This is an isolated synthetic first-read experiment. It asks whether the resident-fused M5 prompt path can shorten the original K32/V64 wait while reproducing the original predictions and the same active state as a same-binary reference. It does not test warm starts, cross-agent sharing, dual histories or an installed selector.

## Fixed comparison

Both arms start a new process on the same 48 GiB M5 Pro, aligned Qwen3-14B affine4 weights and 4× YaRN. Input is limited to the original 32,704 IDs for each of agent A, agent B, the archived maintenance log and the archived dictionary. Each run forces 64 greedy predictions including those after an ordinary stop. Keep every original K32 error in the score.

- The reference uses MLX model preparation and its stock attention with the [K32/V64 writer](../ProjectSelective/stage.py). Both arms quantize K in groups of 32 and V in groups of 64, separately for every chunk and final prompt ID. Weight groups stay at 64.
- The native arm uses the 32K [resident-fused sources](../../docs/prefill/metal-core/holdout/plan.json) for multi-row work. It uses the packed projections and fused gate, up and activation in layers 0–38. Layer 39 keeps the ordinary K and V projections. The first chunk has no historical rows. Historical K and V use the same scale-times-code-plus-bias expression as before, indexing coefficient pairs by 4 and 8 packed words respectively. Current K and V come directly from BF16 views. The original resident attention kernel, projection kernels and fusion source are byte-identical.
- The final prompt ID goes through the ordinary model and asymmetric writer. Both arms use the original K32 native decoder, stock scope and turn timer. The 240 physical buffers each have a 33,792-row head pitch. The six widths are 16, 4, 4, 16, 2 and 2 elements. Allocated KV is 1,643,642,880 bytes. The native consumed-prefix cursor must equal 32,767 after generation.

Only the two registered arms are accepted. No environment default selects a candidate. Input and host checks precede model loading. A missing native path or incomplete forward fails the run. The overlay leaves the installed sources, Release objects, historical experiments and all model files untouched.

## Check and build

Use the research checkout containing this directory and [the audit adapter](../ProjectFastAudit). The parent files must be available as local Git blobs at revision `f00d709deaa8706401529fdce26e18aec89fdb4e`. Point PBENCH at the existing private M5 benchmark directory with `sourcem5attnl`. XCODE is the same pinned Release build used for K32. The build verifies MLX Swift 7ede4fd6 and MLX Swift LM f7184693. Registration compares the actual object files to the K32 evidence. The stager takes only Swift sources from PBENCH. The private generated Metal headers remain under the ignored build directory.

~~~bash
R=Research/ProjectFastK32
STAGE=ef211da71b490b0f26e3e89410e8a28bcd00e2baa56d670b05d479ceaf718976
python3 -I -B -S "$R/test_stage.py" --pbench "$PBENCH"
python3 -I -B -S Research/ProjectFastAudit/replay_test.py
test "$(python3 -I -B -S "$R/stage.py" --pbench "$PBENCH")" = "$STAGE"
~~~

Only the coordinator stages and builds in a fresh directory. Run these steps once under the existing exclusive queue.

~~~bash
S="$PWD/.build/project/fast-k32-01"
test "$(python3 -I -B -S "$R/stage.py" --pbench "$PBENCH" --out "$S")" = "$STAGE" &&
    bash "$S/build.sh" "$XCODE"
~~~

The parent K32 stage SHA-256 is `82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637`. The 15 M5 input digests come from holdout plan SHA-256 `0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82`. The original K32 executable used for the prior predictions is `4f8e9977a8daf747fc7d68056ddd5db63437bb22fa956e40957077dfeadabefb`.

## Register, measure and replay

Use the independent ProjectFastK32Check runner in the coordinated quality checkout with the original K32 evidence, its two receipts, the pinned tokenizer and a new private result directory. Keep the same executable throughout. The coordinator supplies both queue flags and obtains the lock for every device launch. These commands assume absolute paths and a tokenizers-enabled Python interpreter.

~~~bash
F="$QUALITY/Research/ProjectFastK32Check/fast.py"
SOURCE=(--screen "$K32_FOLDER" "$K32_PIN" "$K32_EVIDENCE")
"$PY" -I -B "$F" init "$D" "${SOURCE[@]}" --tokenizer "$T" --cli "$S/oscilla" --stage-pin "$STAGE"
# Retain the printed registration pin. Use one registered index at a time.
"$PY" -I -B "$F" run "$D" "${SOURCE[@]}" --cli "$S/oscilla" --pin "$PIN" --index "$I"
"$PY" -I -B "$F" replay "$D" "${SOURCE[@]}" --pin "$PIN" --tokenizer "$T" --partial
# After all jobs, replay without --partial. Save its evidence digest and recheck.
"$PY" -I -B "$F" replay "$D" "${SOURCE[@]}" --pin "$PIN" --tokenizer "$T" --evidence "$EVIDENCE"
~~~

Indices 0–7 are the audit pairs for agent A, agent B, the archived maintenance log and the archived dictionary, in order. The reference goes first for A and the log. Indices 8–15 repeat these four cases for timing and reverse the order within each pair. One timing pair per case supports a screen only.

The runner sets `OS_FAST_K32` to `reference` or `native` and `OS_FAST_K32_AUDIT` to `1` for the separate physical checks or `0` for timing. Raw invocation is `oscilla probe <registered-file> --kv-bits 4 --max-tokens 64`. Stdout preserves the original K32 schema. A single stderr line prefixed by `M5_K32 ` identifies the input file, route, geometry and counters. Both arms verify 40 layers × 17 appends. The native arm verifies 3,120 projections, 195 projection tails, 585 history calls, 39 history tails and 624 fusions. The reference reports zero for those five native counts. These count host graph operations. They cannot measure GPU execution time.

Keep physical-check runs separate because the initial snapshot delays the first ID. Compare all 240 head-strided plane digests after prefill and after decode and confirm the original prefix remains unchanged. Timed runs require a null audit. Compare all 64 IDs against the prior K32 run on **both** arms, plus the original score, memory coverage, power, swap-outs and complete registered orders. Reject any precision or route mismatch, and preserve failed trials. The service metric is time from prepared IDs to the first token. Model loading and document preparation are outside that clock. A successful result here would establish parity on four seen prompts only. The prior G64 speedup and K32 quality result cannot be combined into a measured fresh-read gain.
