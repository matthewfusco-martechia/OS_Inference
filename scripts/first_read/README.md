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

## Long-context attention follow-up

The second campaign uses the directory name `attention2` and a separate seed sequence. Keep the frozen runner and the reference, previous and experimental executables in separate directories. The scripts are tied to the original AWS test window. Verification from saved JSON has no AWS dependency or deadline.

1. Run `attention_sweep.swift` with generated Metal sources from `attention_source.py`. The default sweep compares merged history and current-chunk reads with separate dispatches. Set `OS_PREFETCH_SWEEP=1` to test alternate buffering instead. The synthetic input deliberately makes rounded history differ from current values so a boundary error is visible.
2. Use `layer_profile.py` for short 32K timing probes. Omit the first layer when computing medians. Each probe exits after its requested number of complete layers. Its times never enter the end-to-end comparison. `OS_LAYER_PROBE` must be absent for a measured run.
3. A successful `tune:0` run is required before choosing a configuration. `attention_confirm.py` pins the selected, previous and original executable digests and the generated Metal sources. It refuses to reuse a changed file or switch candidates after seeing results. The first two controls for the dictionary task were available before selection. Only the original and previous builds were run on those controls.
4. Use a separate routing input for the active-cache check. Run the three methods on all four fresh prompts at each length. Report the ratio of paired means and the highest sampled process estimate. A single screen cannot establish the 30% target.

For a saved comparison, copy the experiment records to a scratch directory before replaying them. From the research branch root, run the following with Python 3.

```sh
scratch=$(mktemp -d)
for file in controls.json trials.json plans.json; do
    cp "docs/prefill/attention2/$file" "$scratch/"
done
python3 -I -B -S scripts/first_read/attention_report.py "$scratch"
python3 -I -B -S scripts/first_read/test_attention.py "$scratch"
for file in report.md summary.json verified.json; do
    cmp "$scratch/$file" "docs/prefill/attention2/$file"
done
```

The negative tests alter the last forced prediction, cache digest, binary or Metal digests, order, timings, prompt and reuse fields in memory. A valid replay must reject those changes. Comparing hashes checks agreement on these fixtures and cannot establish equivalent behavior for every model or prompt.

## Shared weights and array lifetimes

The [follow-up archive](../../docs/prefill/attention3/README.md) contains seven short profiles and a separate comparison on the 32,704-token logbook. Only the latter measures a full request. All of the checks below use the saved data. They need Python 3 and no model, credentials or Metal hardware. Run from the research branch root at the revision containing the study.

```sh
folder=docs/prefill/attention3
python3 -I -B -S scripts/first_read/verify_screen.py "$folder"
python3 -I -B -S scripts/first_read/test_screen.py "$folder"
python3 -I -B -S scripts/first_read/memory_samples.py "$folder"
```

`verify_screen.py` regenerates the three sets of modified sources in memory. It compares each file with the build manifest, verifies the layer timing table, matches executables and Metal sources, and checks the logbook and routing runs against the frozen controls in `attention2`. It reuses the independent comparison checker. `test_screen.py` mutates copies of those records to test the rejection paths. `memory_samples.py` reconstructs process estimates from the numeric counters for both studies.

### Reconstructing the original experiment

The M4 used the isolated layout above with the `dayp` build as its control. The `attention3` folder held the trial scripts. The layer probe used a fresh logbook session for each build, with a control at each end. The same inference lock covered the entire sequence. The lease dates in the runners have expired for any later reproduction.

To recreate the three scratch trees, copy the ten source files listed in `builds.json` from this directory into each of `sourcedaymem`, `sourcedayspeed` and `sourcedaymix` under `pbench`. Copy the measurement and staging scripts into `attention3`. Start with an empty `results/attention3` next to `pbench`. In the original setup, staging from `pbench` used these commands.

```sh
python3 -I -B -S attention3/attention_memory.py sourcedaymem
python3 -I -B -S attention3/attention_speed.py --weights sourcedayspeed
python3 -I -B -S attention3/attention_speed.py --weights sourcedaymix
python3 -I -B -S attention3/attention_memory.py sourcedaymix
for build in daymem dayspeed daymix; do
    (cd "source$build" && shasum -a 256 *.swift *.py build.sh > staged.sha256)
done
```

`profile_variants.sh` checked the staged hashes, built each variant, ran the numerical checks, then timed six layers per configuration. The full screen used `paired.py` in a separate invocation with no layer instrumentation and the following sequence.

```text
32704:tune:0:dayp:attnclip:768
32704:tune:0:daymix:attnspeedw:768
32704:audit:0:daymix:attnspeedw:768
```

The cache digest comes from a separate diagnostic executable. Its elapsed time and process peak are excluded from the latency and memory comparison.
