# OS Inference · Inkling experiments

This branch adds an experimental text runner for the mixed 2-bit and 3-bit OSLO Inkling 2 Mini checkpoint. The C++ session and Metal kernels operate inside a vMLX graph. Use [InklingBench](Apps/InklingBench/README.md) for its dependency pins, staged package requirements and build commands. The standard Qwen3 command below uses a separate loader.

| Question | Start here |
| --- | --- |
| How do I run Inkling? | [Build, model layout and profiles](Apps/InklingBench/README.md) |
| What changes on an ordinary M4? | [Latency, answers and memory on a 24 GiB M4](docs/m4/README.md) |
| How did it perform on an M5 Pro? | [Tuned kernels](docs/inkling/kernels/README.md) and [repeat tests under variable load](docs/inkling/throughput/README.md) |
| What runs outside vMLX? | [Integration and limitations](docs/inkling/README.md) |

For a check without model weights, run `bash scripts/check_inkling.sh` on a Mac with Xcode and the Metal toolchain. It compiles the standalone session test, checks the comparison protocol and compiles the expert shader.

[Main engine and setup](https://github.com/matthewfusco-martechia/OS_Inference) · [Public commit index](https://github.com/matthewfusco-martechia/OS_Inference/blob/main/docs/revisions.md)

## Run the Qwen3 reference on a Mac

Build with Xcode, Swift 6.2 or newer and the MLX dependencies pinned in this checkout. A Metal-capable Apple silicon Mac is required. Set `OSCILLA_MODEL_DIR` to a local aligned model directory. If a shard has an unaligned header, create a **new** directory first.

```sh
lockf /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/prepare-model.py "$SOURCE_MODEL" "$ALIGNED_MODEL"
export OSCILLA_MODEL_DIR="$ALIGNED_MODEL"
export OSCILLA_4B_MODEL_DIR="$REFERENCE_MODEL"
lockf /private/tmp/oscilla-heavy-inference.lock scripts/check.sh --strict
```

The preparation step shares already aligned weight files by hard link when possible. Treat both directories as read-only. It pads the other JSON headers with spaces and verifies that the weight payloads are unchanged. No download or preparation happens during inference.

```sh
lockf /private/tmp/oscilla-heavy-inference.lock ./oscilla ask "Explain how a cache works."
lockf /private/tmp/oscilla-heavy-inference.lock ./oscilla chat
```

The command streams text to standard output. In chat, enter one question per line and use `/quit` to leave. A conversation lives only in that process. The default maximum answer length is 512 tokens. Use `--max-tokens N` to select a different limit. Both the prompt and the output allowance must fit the model’s configured context. The default chat template disables Qwen3 thinking.

## Execution path

- `Sources/OscillaEngine` contains the C++ session, token history and backend interface. Its Apple checkpoint reader uses Foundation for JSON. Metal calls stay in the Metal backend. The backend reuses the reference shader source, handles wider normalization rows and selects the output weights from the model configuration.
- `OscillaSessionKit` in the local package under `Apps/BaselineBench` exposes `Oscilla(directory:)` and `ask(_:maxTokens:onText:)`. Use a single serial caller per instance. The app and command share this API.
- Pinned MLX processes the prompt and computes its first prediction. C++ and Metal produce the following predictions. Both stages use the same mapped shards and attention cache. The next turn processes the suffix after the longest verified token prefix. A new session starts with an empty cache.
- Generation is greedy. The loader currently accepts the dense Qwen3 layout with BF16 activations and affine 4-bit weights in groups of 64. The Metal shaders and the Apple prompt adapter are platform-specific.

## Verify the Mac target

`scripts/check.sh --strict` runs the quick unit suite, existing Swift parity checks, both release builds, and reduced output, streaming and follow-up checks on both models. Add `--full` for slower unit tests. The script prints a temporary log directory with per-model JSON summaries. The 4B folder can also be supplied through the original `OSCILLA_MODEL_DIR` setting with `OSCILLA_14B_MODEL_DIR` for the new model.

For the full correctness comparison, use the 14B folder as `OSCILLA_MODEL_DIR`. Use `--memory-only` to record memory during a single correctness pass without publishing timing. Run the five-pair timing command only on an otherwise idle Mac, with sufficient memory and free disk for swap.

```sh
lockf /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/compare.py --output .build/correctness.json
lockf /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/compare.py --memory-only --output .build/memory.json
lockf /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/compare.py --measure --output .build/comparison.json
```

The fixed-length tests continue past an end marker to compare every requested token. The conversation test stops at the end marker, checks cache reuse and compares a warm answer with a fresh process given the exact full transcript. The long probes use public dictionary entries from the macOS distribution of Webster’s Second International (`web2`) with records at roughly 5%, 50% and 95%. The generator in `tests/fixtures` reproduces the frozen inputs with the public 14B tokenizer. These are narrow retrieval checks. They do not prove general long-context quality.

The timing run alternates MLX and Oscilla five times per workload. It reports median writing speed, time to the first token after loading, and peak macOS process footprint. Clean mapped file pages can reside in physical RAM without counting toward that footprint. The report also records each process’s maximum resident set in bytes using macOS `wait4`. These counters overlap and should never be added. Neither gives total system RAM use. A maximum supported context requires additional evidence beyond one successful prompt.

See [the approved milestone](docs/M1-acceptance.md) for the thresholds.

For a separate snapshot of the model files while a memory-only run is active, set the same model directory and run `python3 -I scripts/weight_residency.py --output .build/weight-pages.json`. This uses macOS `mincore` to count file bytes in resident pages without reading the weights. This snapshot covers the shared file cache across processes. It is neither a peak nor exclusive to one engine. Leave this diagnostic off during timing.

### Check the configured context limit

With the aligned 14B model and Python `tokenizers` 0.22.2, the separate capacity probe regenerates the public dictionary prompt in a temporary folder. It first checks that the local tokenizer reproduces the frozen 32K input. Choose a new output path for each run. The total includes 64 generated tokens.

```sh
lockf /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/context_capacity.py --total 40960 --pairs 2 --output .build/context-limit.json
lockf /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/context_capacity.py --total 40960 --resident --output .build/context-memory.json
python3 -I scripts/resident_memory.py .build/context-memory.json --output .build/context-resident.json
```

Pairs reverse the starting engine each time. Whole-Mac memory, swap and shared weight pages are sampled while both engines run in turn. Diagnostic speed readings include sampling overhead. Use the five-pair comparison on an idle Mac for performance claims.

The `--resident` pass suppresses speed readings. It samples the child process with macOS `footprint` about once a second. Its raw resident columns use dirty bytes minus swapped or compressed bytes, plus clean and reclaimable bytes. See `man footprint` for definitions.

Use `resident_memory.py` for the working set estimate. Metal can pin mapped weights whose wired bytes exceed all the resident columns for the mapped file row. In each sample, the script counts the larger of those two values for that row, assuming maximum overlap. It uses total wired memory as a floor and then finds the peak. The estimate includes shared pages and can miss brief peaks or file pages held outside the process. Keep it separate from `mincore`, RSS and app footprint. Never add their peaks.
