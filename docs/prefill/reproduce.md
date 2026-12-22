# Reproducing the prompt tests

Use an otherwise idle Apple Silicon test host, one GPU process at a time. The original experiment ran on a 24 GiB AWS Apple M4 with no concurrent inference. Run the commands on a test host with the model already staged. Use the extended Qwen3-14B 4-bit profile described in the [engine setup](../../README.md), 4× YaRN, a tokenizer matching version 0.22.2, and the macOS dictionary. Set `OSCILLA_MODEL_DIR` to the aligned extended profile.

## Builds

Use the same Release toolchain and dependency pins for both binaries. The control comes from revision `563f23e`. Give each binary access to its own adjacent MLX and tokenizer bundles. In a checkout with Xcode installed, build both revisions with the `oscilla` scheme from `Apps/BaselineBench`. Preserve the executable and resource bundles for each.

On the AWS Command Line Tools host we had the previously built Release objects for the pinned MLX, tokenizer and Oscilla dependencies. We re-emitted Swift module metadata using their corresponding source lists with Swift 6.4.4 for the installed SDK. We then compiled the baseline and candidate session wrapper and command with Swift optimization and whole-module optimization, linking each to the same dependency objects. We kept the same Metal libraries. The original unmodified executable, rebuilt control and candidate have separate timings in [trials.json](trials.json).

## Paired requests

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

## Matrix microbenchmark

[Swift source](projections.swift) and [measurements](projections.txt) use the same MLX build. Each shape uses fixed-seed random BF16 activations and a quantized random weight matrix. We warmed each method and recorded the second-fastest of four synchronized observations. The count of unequal BF16 outputs is relative to packed affine4 multiplication on the same inputs. These timings cover individual operations. End-to-end projections use the actual Qwen3 weights.
