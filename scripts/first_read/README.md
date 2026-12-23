# First-read experiments on the AWS M4

These scripts run from a disposable copy of the Qwen3-14B benchmark. They do not alter the packaged engine, native decoder, the weights or the K/V precision. Use the isolated research branch to inspect the experiments. The scripts depend on the [overnight setup](../overnight/README.md) and the [original M4 build](../../docs/prefill/reproduce.md).

## Performance and quality checks

Use 8,192 and 32,704 prepared tokens. Begin each request in a separate initialized session. Retain the 2,048 and 2,044 token chunk boundaries, the 4× YaRN profile, 4-bit affine weights and cache, and the standard decoder. Measure elapsed engine time to the first token from prepared input IDs. Startup, networking, file reading and tokenization are outside the timer. Collect the sampled process memory estimate including mapped model pages. Exclude any swap-outs.

1. Use the two original selection prompts only for screening. Compare a candidate's 64 predictions and scored answer against the pinned original on the exact document.
2. Run a separate diagnostic routing document. Check all predictions and the digest of 40 layers of active quantized key/value state. The audit covers 377,487,360 bytes at 8K and 1,507,000,320 bytes at 32K. Exclude diagnostic time from the performance comparison.
3. Choose the mode and cache limit before evaluating new documents. Compare dictionary, logbook, code and routing prompts with new seeds. Use `--repeat-prior` with `confirm.py` to audit the overnight winner and time it again on the same inputs. Rotate all three modes across the four documents. An interrupted comparison can resume an existing validated record. Retain every completed pair.
4. Check all 256 forced predictions, including those after the first stop, and score the visible answer separately. A match can reproduce an incorrect answer. These checks cannot establish general model equivalence.
5. Compute wait reduction from the ratio of paired mean times. Compare peak memory to both the original and the overnight optimized paths. Overnight figures used different documents. The 30% target applies against the original engine, at each length separately.

## Isolated builds

The original benchmark tree is at `3369cc7`. The reference executable and hash list come from the locked overnight trial plan. Launch as the unprivileged benchmark user under the shared inference lock, with the pilot's existing per-command timeouts. Never reuse an old build name. The fixed UTC cutoff in `paired.py` is specific to the original lease. The scripts do not create or release an instance.

The AWS layout uses sibling folders `pbench`, `qwen`, and `results`. In `pbench` the immutable build scaffold is `fastfreshg2`, with `buildfreshg2.sh`, the pinned MLX dependency in `quickfreshg2`, prebuilt modules in `lib` and `headers`, and the diagnostic patch in `fastnight2`. Copy this directory's build sources to `source<build>` and the measurement scripts to `day1`. Run `bash source<build>/build.sh <build>` in `pbench`. The build script stages the sources, checks the activation implementation and creates separate benchmark and audit executables. The generated MLX Steel source is extracted from the pinned checkout on the host. The repository stores only the adaptation code. Metal source digests for the specialized attention path must match across both executables.

Run `python3 -I -B -S day1/test_reports.py` from `pbench` with the overnight results mounted. From `qwen`, `paired.py` accepts a private results bucket and trial specifications of the form `length:phase:index:build:mode:cacheMiB`. The `confirm.py` arguments are the private bucket, length, `build:mode:cacheMiB` and number of document pairs. It verifies the audit first, resumes matching files and stops at the first detected discrepancy. `summarize.py` reads the saved records in `results/day1` plus the sibling `night1` trial set and plan. It recalculates the pairs independently of the completion flags.

## Implementation notes

- `DayScratch` reuses up to 400 MiB of page-aligned buffers after the MLX array finalizer releases them. The independent allocator cache limit is scoped to prompt processing. Neither limit caps total process memory.
- `HiddenPack` combines the BF16 activation and the packing needed by the next projection. It preserves the cast before sigmoid and multiplication. In the dual-output mode it also widens the BF16 result for the CPU.
- `SplitWeights` unpacks directly into two output matrices with the same BF16 rounding. Tests compare CPU and GPU slices against the pinned dequantizer at all three projection shapes.
- `Tiles` changes the GPU matrix layout. `AttentionTiles` holds the causal reduction at 16 keys per step and changes the placement of query, key and value data. The CPU and GPU each compute whole dot products. Tests on random inputs precede the model-level checks.
- `edge.swift` reproduces a numerical change for four- and eight-row queries. Keep the original quantization boundaries and avoid tiny attention calls. The divergent schedule is excluded.
- `LayerSchedule` is an experimental 32K implementation. It is preserved for comparison only. A matching cache alone does not establish a performance gain.
