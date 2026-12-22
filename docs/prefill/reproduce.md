# Reproducing the prompt tests

Use an otherwise idle Apple Silicon test host, one GPU process at a time. The original experiment ran on a 24 GiB AWS Apple M4 with no concurrent inference. Run the commands on a test host with the model already staged. Use the extended Qwen3-14B 4-bit profile described in the [engine setup](../../README.md), 4× YaRN, a tokenizer matching version 0.22.2, and the macOS dictionary. Set `OSCILLA_MODEL_DIR` to the aligned extended profile.

## New documents on the M4

For the follow-up experiment, use the original executable from `563f23e` and the split executable from `9a5f633`. Build the grouped executable from the revision that includes `--grouped-prefill`. All three use the same tokenizer, checkpoint, YaRN settings and 4-bit K/V layout. Keep the old binaries separate. Changing a symlink while running a series can silently mix builds.

Build the standalone C++ check with the Apple SDK in a scratch folder. This checks the row and column boundaries, pointer validation and SGEMM layout without loading a model.

```sh
scratch="$(mktemp -d)"
clang++ -std=c++17 -O3 -Wall -Wextra -Werror -I Sources/OscillaEngine/include \
    scripts/check_split_projection.cpp Sources/OscillaEngine/PromptProjection.cpp \
    -framework Accelerate -o "$scratch/check"
"$scratch/check"
```

Use a dedicated test host. Set `REF`, `SPLIT` and `GROUPED` to absolute paths to the three commands. Set `PYTHON` to the interpreter with the pinned tokenizer installed. Launch one new process per observation. The wrapper below sets the executable used by the existing sampler. It uses the same ID validation and output scoring for all three builds. Use the system dictionary and the pinned tokenizer for reproducible prompt IDs. The maintenance log uses a deterministic pseudorandom generator.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
out="$(mktemp -d)"
first_read() {
    local mode=$1 total=$2 doc=$3 seed=$4 name=$5 exe
    case "$mode" in
        ref) exe="$REF" ;;
        split) exe="$SPLIT" ;;
        grouped) exe="$GROUPED" ;;
        *) return 2 ;;
    esac
    /usr/bin/lockf -k /private/tmp/oscilla-heavy-inference.lock "$PYTHON" -I -B - \
        "$exe" "$mode" "$total" "$doc" "$seed" "$out/$name.json" <<'PY'
import hashlib, json, os, runpy, sys
from pathlib import Path
exe, mode, length, doc, seed, dest = sys.argv[1:]
path = Path(dest)
if path.exists():
    raise FileExistsError(path)
bench = runpy.run_path("scripts/long_context.py")
bench["compare"]["native"].__globals__["CLI"] = Path(exe)
bench["benchmark"](Path(os.environ["OSCILLA_MODEL_DIR"]), "oscilla-q4", int(length), path,
                   max_swapout_gib=2, max_seconds=850, seed=int(seed), document=doc,
                   split_prefill=mode == "split", grouped_prefill=mode == "grouped")
record = json.loads(path.read_text())
record["exe_sha"] = hashlib.sha256(Path(exe).read_bytes()).hexdigest()
path.write_text(json.dumps(record, indent=2) + "\n")
PY
}
first_read ref 2112 dictionary 0 warmup
for mode in ref split grouped
do
    first_read "$mode" 8256 dictionary 0 "$mode-8"
    first_read "$mode" 32768 dictionary 0 "$mode-32"
    first_read "$mode" 8256 logbook 7439 "$mode-log8"
    first_read "$mode" 32768 logbook 8217 "$mode-log32"
done
for mode in split grouped
do
    "$PYTHON" -I scripts/compare_first_reads.py \
        --pair "$out/ref-8.json" "$out/$mode-8.json" \
        --pair "$out/ref-32.json" "$out/$mode-32.json" \
        --pair "$out/ref-log8.json" "$out/$mode-log8.json" \
        --pair "$out/ref-log32.json" "$out/$mode-log32.json" \
        --output "$out/$mode.json"
done
```

The labels 8K and 32K refer to 8,192 and 32,704 input tokens. The command reserves 64 additional predictions. The default CLI begins each trial with an empty prompt cache. The separate 2,048-token warm-up gives the OS an opportunity to page in the weights and is excluded. Vary the build order across runs. The first study tested the split build before the original on the 32K maintenance log, and the original before the split build on the 8K log. Check both the generated tokens and their answer scores. Keep failed comparisons for diagnosis.

## Builds

Use the same Release toolchain and dependency pins for all binaries. The control comes from revision `563f23e`. Give each binary access to its own adjacent MLX and tokenizer bundles. In a checkout with Xcode installed, build each revision with the `oscilla` scheme from `Apps/BaselineBench`. Preserve the executable and resource bundles for each.

On the AWS Command Line Tools host we had the previously built Release objects for the pinned MLX, tokenizer and Oscilla dependencies. We re-emitted Swift module metadata using their corresponding source lists with Swift 6.4.4 for the installed SDK. We then compiled the baseline and candidate session wrapper and command with Swift optimization and whole-module optimization, linking each to the same dependency objects. We kept the same Metal libraries. The original unmodified executable, rebuilt control and candidate have separate timings in [trials.json](trials.json).

For the new candidates we also rebuilt `PromptProjection.cpp` against the matching header with Clang C++17 and `-O3`, linked Accelerate and recompiled the Swift adapter and CLI. The pinned dependencies and Metal libraries stayed the same. We checked the root Swift package separately with a fresh scratch directory and the native SwiftPM backend. That backend is deprecated. A full Xcode test run remains outstanding.

## Inspect the cache after a new prompt and an edit

Use a disposable checkout of the grouped revision for the diagnostic build. The [patch](cache-audit.patch) takes a SHA-256 digest immediately after prefill, before native generation. It reads each active row of every key, value, scale and bias tensor, in layer and head order. The unfilled capacity at the end of each head is excluded.

```sh
git apply --check docs/prefill/cache-audit.patch
git apply docs/prefill/cache-audit.patch
# Rebuild the grouped revision as above and set AUDIT to its diagnostic executable.
/usr/bin/lockf -k /private/tmp/oscilla-heavy-inference.lock "$PYTHON" -I -B \
    scripts/check_prefill_cache.py --executable "$AUDIT" --output "$out/state.json"
/usr/bin/lockf -k /private/tmp/oscilla-heavy-inference.lock "$PYTHON" -I -B \
    scripts/check_prefill_cache.py --executable "$AUDIT" --through-eos --output "$out/state_long.json"
```

The [test](../../scripts/check_prefill_cache.py) asks about a Python function in 7,168 tokens of build logs, then changes its argument. It compares each grouped-session request with a fresh process of the same diagnostic executable with optimization disabled. The first request groups four chunks. The edit reuses 5,376 tokens and rereads one chunk. Keep both requests out of performance summaries. The separate [checks](checks.json) include an earlier split-only projection audit, with each CPU/GPU result compared as raw BF16 bits to the packed linear operation on the same input. That audit uses a 4,096-token maintenance log with seed 5798.

The first run forces 64 predictions on each input. The second allows the answer to finish, stopping at the end marker or 512 tokens. Both checks require identical predictions and active cache digests. They report adherence to the number-only instruction separately, so a shared model error stays visible.

For the column-only meeting trial, run the command under Regression checks with `--split-prefill` and use `$SPLIT` for the candidate. Keep the output in a separate file.

## Earlier paired requests

Set `REF` to the original binary, `NEW` to the candidate, and `PYTHON` to the Python interpreter with the pinned tokenizer installed. Use new paths for every measurement. This example requires both executables to be absolute paths.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
out="$(mktemp -d)"
bench_request() {
    /usr/bin/lockf -k /private/tmp/oscilla-heavy-inference.lock "$PYTHON" -I scripts/prompt_reuse.py "$@"
}
bench_request --executable "$NEW" --dense-prefill --cases original edited reordered --output "$out/shared.json"
for question in reordered edited original
do
    bench_request --executable "$REF" --cases "$question" --output "$out/$question.json"
done
bench_request --output "$out/shared.json" --compare-with "$out/original.json" "$out/edited.json" "$out/reordered.json"
```

Omit `--dense-prefill` to isolate prefix reuse with packed projection weights. Run either executable with just `--cases original` for a fresh single-prompt trial. Add `--total 32768` to every measured invocation for 32,704 input tokens plus 64 forced predictions. The comparison checks actual prompt IDs, all output IDs, exact answer text, cache format, reuse boundary and output length. It checks the expected eight codes separately. Its timer begins with token IDs in memory and a loaded session. It excludes process startup and tokenization. The release probe also records time to first text and generation speed.

The initial first-read screen used the polling and memory sampler in `scripts/long_context.py`, selecting the appropriate binary and enabling the dense flag for the candidate. It sampled macOS footprint periodically. The independent-request tests above use lighter system sampling and omit peak memory. Compare timings within a given pair. The 4,096-token step and history-only cache variations were discarded after screening and are not product flags.

## Regression checks

```sh
/usr/bin/lockf -k /private/tmp/oscilla-heavy-inference.lock "$PYTHON" -I scripts/check_prompt_prefill.py \
    --reference "$REF" --executable "$NEW" --output "$out/replay.json"
```

This exercises two queries about one meeting, a changed field near the start, a different chunk width and a short question. It compares 24 forced tokens per prompt with fresh original processes, then checks the actual answers. Run `scripts/check_long_context.py` and `scripts/compare.py --quick` with the candidate installed in its expected local Release path for the normal conversation path.

## Attention measurements

Run [attention.swift](attention.swift) against the same pinned MLX build. The [measurements](attention.txt) report the number of query and key rows, the point where the query is divided (zero means undivided), the count of differing output elements and the median of three synchronized measurements after a warm-up, truncated to whole milliseconds. These are synthetic causal attention calls with 40 query heads and 8 K/V heads. The 2,044-row test with 32,704 keys approximates the last prompt chunk. Actual prefill reserves the final token for sampling.

## Matrix microbenchmark

[Swift source](projections.swift) and [measurements](projections.txt) use the same MLX build. Each shape uses fixed-seed random BF16 activations and a quantized random weight matrix. We warmed each method and recorded the second-fastest of four synchronized observations. The count of unequal BF16 outputs is relative to packed affine4 multiplication on the same inputs. These timings cover individual operations. End-to-end projections use the actual Qwen3 weights.
