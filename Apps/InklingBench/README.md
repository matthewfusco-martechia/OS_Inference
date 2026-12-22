# Inkling native expert backend

Experimental text-only path for OSLO Inkling 2 Mini (8,900,222,485 bytes). The normal Qwen3 loader remains strict. Use the dedicated runner for Inkling. No model conversion, draft weights or cloud calls are needed.

## Execution boundary

The engine's OscillaInkling.h API controls a single generation request, validates tokens, queues one prediction ahead and drains pending work when the caller stops. Generate.cpp is also compiled in the normal OscillaEngine target. Dispatch.hpp and Experts.metal.inc implement single-token routed gate/up, gated activation and down projections. They operate on the existing packed affine weights and eight selected experts per layer visit. The projection arithmetic follows MLX affine qmv and the activation follows the Inkling model. BF16 rounding and split three-bit fields matter for parity.

The adapter in Native.cpp uses a lazy Metal primitive and the same command encoder as vMLX. It feeds the next token without a CPU-to-GPU copy and counts actual GPU expert blocks. On every request the harness verifies 48 blocks per single-token step, including any scheduled lookahead, and zero on the reference. The graph uses vMLX for loading, prompt evaluation, embeddings, convolution state, residuals, attention and logits. The optional profiles below replace selected operations inside this graph. MLX owns the memory, scheduling and argmax. This is a hybrid backend. It does not expose Inkling via the dense Qwen3 osc_open API.

## Build and compare on Apple silicon

Use a local staged native Packages directory with OsaurusCore and its cached vmlx-swift checkout at 268f7d14f6fdfd116a48966f38bf7dde6fa7e0f4. The build makes a temporary APFS clone and modifies only that copy. The target includes the same engine C++ source used by SwiftPM. Reuse the generated scratch.path for incremental builds. The local checkpoint directory must contain the original shards and the standalone config without mtp_config.

From the engine root, set OSCILLA_PACKAGES and OSCILLA_MODEL_DIR to absolute paths. SUITE is a JSON list of pre-tokenized requests with unique name, ids and limit fields. Include a warm case first. A reference file is optional and consists of one JSON object per line with name and tokens fields. Use fresh output directories.

```bash
bash scripts/check_inkling.sh
bash Apps/InklingBench/build.sh
# Set OSCILLA_PYTHON to an environment with the tokenizers package.
./oscilla inkling "Explain why the Moon has phases."
./oscilla inkling --profile tuned "Explain why the Moon has phases."
./oscilla inkling --profile compact "Explain why the Moon has phases."
SUITE=tests/fixtures/inkling-combined.json
SHORT_SUITE=tests/fixtures/inkling-short.json
python3 -I scripts/inkling_compare.py "$SUITE" .build-inkling/comparison
python3 -I scripts/inkling_compare.py "$SHORT_SUITE" .build-inkling/repeats --pairs 2
```

The comparison automatically uses the OS Inference lock. Do not wrap it with another lock. Both arms run in fresh processes using one Release binary, temperature zero, uncompressed cache and the same prompt IDs. The control uses vMLX TokenIterator and the unmodified MLX affine gather operations. The hybrid uses the Oscilla C++ session with native expert blocks. The runner rejects incomplete trials and records the first mismatch per case. The reference and the native counters both need to pass.

Decode speed pools tokens after the first over time after first-token delivery. Response durations include prompt evaluation and final synchronization, excluding loading, tokenization, display and warm-up. First visible answer means the first ordinary token after marker 200004. Peak MLX allocation excludes other process memory. Whole-machine swap changes and GPU load are diagnostic. Review these before interpreting timing. Long prompts, vision, tool use and multi-turn reuse are outside this pilot.

## Optional kernels

| CLI profile | Benchmark key | Changes |
|---|---|---|
| `standard` (default) | `control` | Separate gate/up, activation and down dispatches |
| `tuned` | `paired-route-q-q81` | Fuse gate/up and activation, pick eight experts in one SIMD group, use the 4-bit attention input projection |
| `compact` | `paired-route-q-q81-compact-depth` | Add exact BF16 storage for eligible decoder weights and parallel depth attention reductions |
| `large-buffer` | `paired-route-buffer1024-q-q81` | Same kernels, raise both MLX command-buffer thresholds to 1024 (operations and MiB) |

The fused operation keeps the BF16 rounding points. It removes one dispatch and one temporary array per visit, or 48 dispatches per single-token step. The router resolves ties by smallest expert index and normalizes the original, unbiased scores. The attention input kernel processes eight output rows per SIMD group with one group per threadgroup. The larger buffer setting can increase peak memory. Use the [measured comparisons](../../docs/inkling/kernels/README.md) when choosing a profile.

The dedicated launcher sets these options only in the child process. The separate `wide` fusion, output projection (`o`) and vocabulary (`head`) experiments remain available in the benchmark. Profiles keep the layer passes, selected expert count, cache precision and draft-free generation unchanged.

The [90 tok/s study](../../docs/inkling/throughput/README.md) compares `compact` with `tuned`. It also tests smaller expert threadgroups (`small`), combined Q/K/V projections (`join`), separate message normalization and projection (`split`) and a different message mix (`mix`). These four experiments require explicit benchmark keys. None is part of `compact`. All changes apply only to the isolated Inkling backend.

## Reproduce the kernel trials

The scripts acquire `/usr/bin/lockf -k /private/tmp/oscilla-heavy-inference.lock` for the entire trial. Use the same persistent file for other heavy jobs and leave `OSCILLA_SUITE_LOCK` unset in the calling shell. A process that removes the file can split the queue across two inodes. Independent software may still compete for resources.

For the original control use a Release build of `eb3227e` with its sibling resource bundles. For the previous tuned build use `21eaf98`. Set BASE to the appropriate InklingBench executable. With `--baseline`, the `mlx`, `control`, `standard` and `tuned` keys use that executable. Explicit kernel combinations and `compact` use the candidate. Omit the flag to compare paths inside a single current build. Set REF to the archived JSONL with a name and token array for every case, or use the output of a fresh MLX reference arm from inkling_compare.py. The trial folders must be new.

```bash
K=.build-inkling/repeat
A=paired-route-q-q81
B=paired-route-buffer1024-q-q81
SUITE=tests/fixtures/inkling-combined.json
python3 -I scripts/inkling_kernels.py "$K/audit" --reference "$REF" --audit "$A" "$B"
python3 -I scripts/inkling_kernels.py "$K/long" --reference "$REF" --suite "$SUITE" \
  --baseline "$BASE" "$A" control mlx "$B" "$B" mlx control "$A"
python3 -I scripts/inkling_results.py "$K/long" --reference "$REF" --suite "$SUITE"

# Python MLX and NumPy for the probes, tokenizers for the held-out examples.
"$OSCILLA_PYTHON" -I tests/inkling_router.py
"$OSCILLA_PYTHON" -I scripts/inkling_dense_probe.py
"$OSCILLA_PYTHON" -I tests/inkling_holdout.py "$K/holdout.json"
python3 -I scripts/inkling_kernels.py "$K/held" --suite "$K/holdout.json" \
  --baseline "$BASE" mlx control "$A" "$B"
"$OSCILLA_PYTHON" -I tests/inkling_holdout.py "$K/holdout.json" --score "$K/held"
```

Audits compare operation outputs with vMLX on a four-token request and synchronize after operations. Exclude them from timings. Timed trials require the expected path, block count, token sequence and stop or length limit. The runner checks for 8 GiB of free space before starting each arm and stops its own child after excessive swap activity (4 GiB systemwide since the start of that arm) or a timeout. Observations of other processes are samples. An idle sample cannot guarantee an idle GPU for the whole run.

## Reproduce the compact profile comparison

Use a separate candidate directory to preserve the previous Release build. Set TUNED to the saved `21eaf98` executable and REF to the reference for the combined suite. The comparison with both profiles in the same binary omits `--baseline`. The summary checks every token and counts how many entire runs and how many individual requests reached 90 tok/s.

```bash
K=.build-inkling/compact-test
SUITE=tests/fixtures/inkling-combined.json
OSCILLA_INKLING_RUNTIME="$PWD/$K/bin" bash Apps/InklingBench/build.sh
BIN="$K/bin/InklingBench"
python3 -I scripts/inkling_kernels.py "$K/audit" --candidate "$BIN" --reference "$REF" --audit compact
python3 -I scripts/inkling_kernels.py "$K/frozen" --require-idle --candidate "$BIN" --baseline "$TUNED" \
  --suite "$SUITE" --reference "$REF" compact tuned tuned compact
python3 -I scripts/inkling_kernels.py "$K/same" --require-idle --candidate "$BIN" \
  --suite "$SUITE" --reference "$REF" tuned compact compact tuned
for NAME in frozen same; do
  python3 -I scripts/inkling_results.py "$K/$NAME" --reference "$REF" --suite "$SUITE"
done
python3 -I scripts/inkling_trace.py "$K/intervals.json" --candidate "$BIN" --reference "$REF" --require-idle
```

The optional `--require-idle` check looks for two consecutive GPU samples at or below 5%, a stable swap-out counter and no recognized competing worker. It skips the launch after five unsuccessful one-second intervals. This catches some work outside the shared queue. The trace command checks the short suite against the token reference, estimates the union of GPU compute intervals during each decode and discards the raw system trace. It excludes 50 ms at either end of each window. Compare throughput using untraced runs.
