# OS Inference · Qwen3 prompt processing

This branch tests how quickly Qwen3-14B can read a new document on Apple silicon. The experiments use 8,192 or 32,704 prepared tokens, an empty prompt cache and greedy output. Decode throughput and the wait for the first token are measured separately.

| Question | Start here |
| --- | --- |
| Did fused projections and direct attention panels help? | [Verified results and throughput requirements](docs/prefill/arch/README.md) |
| Did CPU and GPU overlap improve the first read? | [Verified 8K and 32K results, timing and output checks](docs/prefill/sync/README.md) |
| Did the matrix multiplication changes help? | [8K and 32K comparisons, accuracy and kernel timings](docs/prefill/mm/README.md) |
| How much memory did the feed-forward changes save? | [Verified 8K and 32K measurements, source checks and memory replay](docs/prefill/ff/README.md) |
| Did sharing weights reduce memory? | [Layer profiles, a 32K screen and replayable process measurements](docs/prefill/attention3/README.md) |
| Did the attention changes help? | [Updated timings, memory costs and independent verification](docs/prefill/attention2/README.md) |
| How did the earlier builds compare? | [Eight fresh documents, cache checks and matched predictions](docs/prefill/day1/README.md) |
| How do grouped projections and prefix reuse work? | [Initial M4 study](docs/prefill/README.md) |
| Which measurements can I reproduce without a model? | [Archived results and replay instructions](https://github.com/matthewfusco-martechia/OS_Inference/blob/main/docs/research.md) |
| How were the experimental kernels built? | [First-read scripts](scripts/first_read/README.md) and [build procedure](docs/prefill/reproduce.md) |

The scripts under `scripts/first_read` stage isolated experimental binaries. A normal chat session uses the default execution path. For the public equivalents of the recorded build IDs, see the [revision index](https://github.com/matthewfusco-martechia/OS_Inference/blob/main/docs/revisions.md).

## Run on a Mac

Build with Xcode, Swift 6.2 or newer and the MLX dependencies pinned in this checkout. A Metal-capable Apple silicon Mac is required. Set `OSCILLA_MODEL_DIR` to a local aligned model directory. If a shard has an unaligned header, create a **new** directory first.

```sh
lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/prepare-model.py "$SOURCE_MODEL" "$ALIGNED_MODEL"
export OSCILLA_MODEL_DIR="$ALIGNED_MODEL"
export OSCILLA_4B_MODEL_DIR="$REFERENCE_MODEL"
lockf -k /private/tmp/oscilla-heavy-inference.lock scripts/check.sh --strict
```

The preparation step shares already aligned weight files by hard link when possible. Treat both directories as read-only. It pads the other JSON headers with spaces and verifies that the weight payloads are unchanged. No download or preparation happens during inference.

```sh
lockf -k /private/tmp/oscilla-heavy-inference.lock ./oscilla ask "Explain how a cache works."
lockf -k /private/tmp/oscilla-heavy-inference.lock ./oscilla chat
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
lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/compare.py --output .build/correctness.json
lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/compare.py --memory-only --output .build/memory.json
lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/compare.py --measure --output .build/comparison.json
```

The fixed-length tests continue past an end marker to compare every requested token. The conversation test stops at the end marker, checks cache reuse and compares a warm answer with a fresh process given the exact full transcript. The long probes use public dictionary entries from the macOS distribution of Webster’s Second International (`web2`) with records at roughly 5%, 50% and 95%. The generator in `tests/fixtures` reproduces the frozen inputs with the public 14B tokenizer. These are narrow retrieval checks. They do not prove general long-context quality.

The timing run alternates MLX and Oscilla five times per workload. It reports median writing speed, time to the first token after loading, and peak macOS process footprint. Clean mapped file pages can reside in physical RAM without counting toward that footprint. The report also records each process’s maximum resident set in bytes using macOS `wait4`. These counters overlap and should never be added. Neither gives total system RAM use. A maximum supported context requires additional evidence beyond one successful prompt.

See [the approved milestone](docs/M1-acceptance.md) for the thresholds.

For a separate snapshot of the model files while a memory-only run is active, set the same model directory and run `python3 -I scripts/weight_residency.py --output .build/weight-pages.json`. This uses macOS `mincore` to count file bytes in resident pages without reading the weights. This snapshot covers the shared file cache across processes. It is neither a peak nor exclusive to one engine. Leave this diagnostic off during timing.

### Check the configured context limit

With the aligned 14B model and Python `tokenizers` 0.22.2, the separate capacity probe regenerates the public dictionary prompt in a temporary folder. It first checks that the local tokenizer reproduces the frozen 32K input. Choose a new output path for each run. The total includes 64 generated tokens.

```sh
lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/context_capacity.py --total 40960 --pairs 2 --output .build/context-limit.json
lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/context_capacity.py --total 40960 --resident --output .build/context-memory.json
python3 -I scripts/resident_memory.py .build/context-memory.json --output .build/context-resident.json
```

Pairs reverse the starting engine each time. Whole-Mac memory, swap and shared weight pages are sampled while both engines run in turn. Diagnostic speed readings include sampling overhead. Use the five-pair comparison on an idle Mac for performance claims.

The `--resident` pass suppresses speed readings. It samples the child process with macOS `footprint` about once a second. Its raw resident columns use dirty bytes minus swapped or compressed bytes, plus clean and reclaimable bytes. See `man footprint` for definitions.

Use `resident_memory.py` for the working set estimate. Metal can pin mapped weights whose wired bytes exceed all the resident columns for the mapped file row. In each sample, the script counts the larger of those two values for that row, assuming maximum overlap. It uses total wired memory as a floor and then finds the peak. The estimate includes shared pages and can miss brief peaks or file pages held outside the process. Keep it separate from `mincore`, RSS and app footprint. Never add their peaks.

### Try a 128K conversation on Qwen3-14B

The extended profile uses [Qwen's static 4× YaRN settings](https://huggingface.co/Qwen/Qwen3-14B#processing-long-texts). It points to the same aligned model files and has a separate configuration. Choose a new directory outside the source model. Keep the original profile for shorter conversations because scaling can change short answers. The 131,072-token limit includes chat formatting, all prior turns and the next answer allowance. The command rejects an oversized request without dropping any of the prompt.

```sh
export OSCILLA_MODEL_DIR="$ALIGNED_MODEL"
python3 -I scripts/long_context.py --make-profile "$EXTENDED_MODEL"
export OSCILLA_MODEL_DIR="$EXTENDED_MODEL"
lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/check_long_context.py --output .build/extended-check.json
lockf -k /private/tmp/oscilla-heavy-inference.lock ./oscilla chat --kv-bits 4 --prompt-file "$PROMPT_FILE"
```

The optional UTF-8 text file contains the entire first message including the question. Follow-ups use the same cache. Omit the file for interactive chat. Both the original and extended profiles default to BF16 cache storage. Pass `--kv-bits 4` or use `Oscilla(directory:kvBits:densePrefill:)` with `kvBits: 4` to opt into lossy compression. This choice leaves the model weights unchanged.

The [AWS M4 prompt experiments](docs/prefill/README.md) add two optional paths. On Qwen3-14B, `--dense-prefill` temporarily unpacks large projection matrices into BF16. On the extended profile with the 4-bit cache, `askIndependent` starts a new conversation in the same session and can reuse whole matching prompt chunks. The normal `ask` method continues the conversation. For independent token-ID requests, pass `--independent-ids FILE` once per additional prompt to `oscilla probe`.

The separate quick diagnostic checks 128 greedy tokens on the coding prompt under YaRN, file chat, overflow rejection, and fresh replay of compressed follow-ups with and without a capacity increase. Give it a new output path on each run. Use `lockf -k` consistently across projects to keep the same lock file between runs.

The prompt adapter reserves the cache in its final format. In compressed mode it uses the pinned MLX affine cache with two groups of 64 entries per head, BF16 scales and biases. MLX can unpack a layer temporarily for prompt attention. Metal appends directly to these packed arrays and reads them for each following prediction. Cache storage per 14B token is 46,080 bytes in this mode and 163,840 in BF16. Total process memory also includes the weights, work buffers and runtime. Compression can change the selected tokens.

When an extended 14B prompt needs more than one 2,048-token chunk, each chunk attends to its own original BF16 keys and values and to the unpacked history. Only the 4-bit representation survives the chunk. Short turns still use the standard affine path. Compression is lossy and a different split between turns can change an answer.

During compressed generation, each five-query group can share a single load and unpack of each key and value from position 8,192 onward. Each query has its own softmax state. The generic kernel handles smaller lengths and other head ratios. To compare the two kernels' intermediate results at the partition boundaries on a Mac, run the following from the root of a built checkout.

```sh
xcrun clang++ -std=c++17 -fobjc-arc -O2 -mmacosx-version-min=14 scripts/check_packed_attention.mm \
    -framework Metal -framework Foundation -o .build/check-packed-attention
lockf -k /private/tmp/oscilla-heavy-inference.lock .build/check-packed-attention
```

### Compare both cache precisions

Use a Python environment with `tokenizers==0.22.2` and the two Mac release builds. Run one trial at a time. With the aligned base model for 32,768 and the extended profile for 65,536, 98,304 and 131,072, run the following once per total using a fresh results directory. For performance claims use an idle Mac and repeated alternating pairs.

```sh
(
for engine in oscilla-q4 mlx-q4 oscilla mlx
do
    # Set MLX_BF16_WIRED_GIB=28 to reproduce the separate residency comparison on a 48 GiB Mac.
    set --
    if [ "$engine" = mlx ] && [ -n "${MLX_BF16_WIRED_GIB:-}" ]; then
        set -- --mlx-wired-gib "$MLX_BF16_WIRED_GIB"
    fi
    lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/long_context.py \
        "$@" --max-swapout-gib 48 --max-seconds 1200 \
        --total "$TOTAL" --engine "$engine" --output "$RESULTS/$TOTAL-$engine.json"
done
)
python3 -I scripts/long_context_report.py "$RESULTS"/*-*.json --output "$RESULTS/summary.json"
```

The example stops an individual trial after 48 GiB of cumulative swap-out traffic on the whole Mac or 20 minutes of execution. Both limits are optional. The script saves the measurements and the reason for stopping before it exits with an error. A stopped run provides no final speed or accuracy and cannot establish a context limit.

The MLX iterator with either cache format also supports an optional `--mlx-wired-gib N` request for a process-local memory residency limit. Leave it unset for the default MLX measurement. For a residency comparison, use the same setting for all MLX trials of that cache format and keep those results separate from runs with the original setting. The request applies to wired pages and does not cap total process RAM or change system settings. Keep any interrupted trials. The report script checks that the inputs match and accepts one run per engine and context length.

These diagnostics are separate from the milestone tests. Each engine gets the same token IDs and 2,048-token prefill step. The alternate MLX run requests the pinned iterator's `affine4` scheme and verifies the live cache classes and quantization parameters. Each prompt places eight distinct codes at depths from 3% to 97% in dictionary text and requests them in a different order. Retrieval counts six-digit codes in the correct output positions. The exact-answer flag also requires a numbers-only response. This single synthetic task measures recall and provides no general reasoning score. The report compares the answer through the first stop marker and all 64 forced tokens separately. Prompt tokens plus 64 equal the listed total.

Each process is sampled about every 1.25 seconds using the resident estimate above. Simultaneous sampling and other activity affect timing. The first-token timer excludes model loading. Writing speed covers the 63 subsequent tokens, including any after the stop marker. Swap traffic is for the entire Mac. Report slow paging, a failed process and a wrong answer separately.

To check whether the retrieval score transfers to different codes and a different order, pass the same `--seed` to both runs. Seed 0 reproduces the original prompt. The other seeds keep the dictionary, record positions, instructions and scoring rules fixed. Select the seeds before testing. For each pair, compare the prompt hashes and keep the time to first token separate from decode speed. The 48 GiB Mac example below includes a 22 GiB wired-memory request on MLX to limit paging. Use a fresh results folder.

```sh
(
for seed in 0 4101 4102
do
    set -- oscilla-q4 mlx-q4
    if [ "$seed" = 4101 ]; then set -- mlx-q4 oscilla-q4; fi
    for engine in "$@"
    do
        set --
        if [ "$engine" = mlx-q4 ]; then set -- --mlx-wired-gib 22; fi
        lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I scripts/long_context.py \
            "$@" --engine "$engine" --total 131072 --seed "$seed" --max-swapout-gib 12 --max-seconds 1200 \
            --output "$RESULTS/$seed-$engine.json"
    done
    python3 -I scripts/long_context_report.py "$RESULTS/$seed-oscilla-q4.json" "$RESULTS/$seed-mlx-q4.json" \
        --output "$RESULTS/summary-$seed.json"
done
)
```
