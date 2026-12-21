# Inkling native expert backend

Experimental text-only path for OSLO Inkling 2 Mini (8,900,222,485 bytes). The normal Qwen3 loader remains strict. Use the dedicated runner for Inkling. No model conversion, draft weights or cloud calls are needed.

## Execution boundary

The engine's OscillaInkling.h API controls a single generation request, validates tokens, queues one prediction ahead and drains pending work when the caller stops. Generate.cpp is also compiled in the normal OscillaEngine target. Dispatch.hpp and Experts.metal.inc implement single-token routed gate/up, gated activation and down projections. They operate on the existing packed affine weights and eight selected experts per layer visit. The projection arithmetic follows MLX affine qmv and the activation follows the Inkling model. BF16 rounding and split three-bit fields matter for parity.

The adapter in Native.cpp uses a lazy Metal primitive and the same command encoder as vMLX. It feeds the next token without a CPU-to-GPU copy and counts actual GPU expert blocks. On every request the harness verifies 48 blocks per single-token step, including any scheduled lookahead, and zero on the reference. The graph still uses vMLX for loading, prompt evaluation, embeddings, routing, repeated attention, convolution state, residuals, logits and argmax. MLX owns memory and scheduling of the graph. This is a hybrid backend. It does not expose Inkling via the dense Qwen3 osc_open API.

## Build and compare on Apple silicon

Use a local staged native Packages directory with OsaurusCore and its cached vmlx-swift checkout at 268f7d14f6fdfd116a48966f38bf7dde6fa7e0f4. The build makes a temporary APFS clone and modifies only that copy. The target includes the same engine C++ source used by SwiftPM. Reuse the generated scratch.path for incremental builds. The local checkpoint directory must contain the original shards and the standalone config without mtp_config.

From the engine root, set OSCILLA_PACKAGES and OSCILLA_MODEL_DIR to absolute paths. SUITE is a JSON list of pre-tokenized requests with unique name, ids and limit fields. Include a warm case first. A reference file is optional and consists of one JSON object per line with name and tokens fields. Use fresh output directories.

```bash
bash scripts/check_inkling.sh
bash Apps/InklingBench/build.sh
# Set OSCILLA_PYTHON to an environment with the tokenizers package.
./oscilla inkling "Explain why the Moon has phases."
SUITE=tests/fixtures/inkling-combined.json
SHORT_SUITE=tests/fixtures/inkling-short.json
python3 -I scripts/inkling_compare.py "$SUITE" .build-inkling/comparison
python3 -I scripts/inkling_compare.py "$SHORT_SUITE" .build-inkling/repeats --pairs 2
```

The comparison automatically uses the OS Inference lock. Do not wrap it with another lock. Both arms run in fresh processes using one Release binary, temperature zero, uncompressed cache and the same prompt IDs. The control uses vMLX TokenIterator and the unmodified MLX affine gather operations. The hybrid uses the Oscilla C++ session with native expert blocks. The runner rejects incomplete trials and records the first mismatch per case. The reference and the native counters both need to pass.

Decode speed pools tokens after the first over time after first-token delivery. Response durations include prompt evaluation and final synchronization, excluding loading, tokenization, display and warm-up. First visible answer means the first ordinary token after marker 200004. Peak MLX allocation excludes other process memory. Whole-machine swap changes and GPU load are diagnostic. Review these before interpreting timing. Long prompts, vision, tool use and multi-turn reuse are outside this pilot.
