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

## Feed-forward comparison

The [feed-forward report](../../docs/prefill/ff/README.md) covers a new M4 booking. The three methods at each length are the original reader, the earlier optimized reader and one selected experimental reader. The 8K comparison uses `dayj` as the earlier reader. The 32K comparison uses `dayp`. Compare percentages against the original on the same documents. The report lists incremental gains against the previous optimized reader separately.

### Check the saved measurements

These commands require a complete archive containing `plans.json`, `trials.json`, `memory.json`, `diagnostics.json` and the recorded `plans.sha256`. The [archive](../../docs/prefill/ff) includes these files. Run from the Qwen research branch root with Python 3.11 or later. No AWS access, model or GPU is needed for replay.

```sh
study=docs/prefill/ff
tools=scripts/first_read
python3 -I -B -S "$tools/ff_verify.py" "$study" --require-complete --plans-sha256 "$(cat "$study/plans.sha256")"
python3 -I -B -S "$tools/ff_verify_test.py" "$study"
python3 -I -B -S "$tools/ff_evidence.py" "$study"
```

The first command recomputes per-document matches, relative times, process peaks and target decisions. It exits with 1 on disagreement and 2 on an incomplete comparison. Success means the comparison is complete and matched. Read the last two lines to see which speed and memory targets passed. The second command runs synthetic and mutation checks. The third reconstructs four source transformations in memory, checks staged hashes and recomputes layer timing medians. The digests establish consistency within the supplied evidence. They cannot independently attest to the hardware or execution history.

### Rebuild in an isolated M4 benchmark workspace

Start from the [first-read setup](../../docs/prefill/reproduce.md) and the [overnight harness](../overnight/README.md). This is a research overlay for the pinned Qwen3-14B profile. It assumes a single active process on the M4 and temporarily changes the process-wide MLX allocator limit. Keep the packaged app separate.

1. Place `ref` and the cache-instrumented `state` alongside the `fastfreshg2` source copy, `fastnight2/audit.patch`, `buildfreshg2.sh` and its headers and objects in `pbench`. Place [campaign.py](../overnight/campaign.py) at `fastnight2/run_night.py`. The runner checks its SHA-256 before adjusting the two physical dispatch counters for changed schedules. Keep the earlier sampler, native generation, chunk boundaries and answer scoring intact.
2. Use the Steel generator sources from MLX Swift 0.33.1 (`4838dd67987ffb10bfa75005cdf5f8766171d3e8`) under `quickfreshg2/.build/checkouts/mlx-swift`. Link the Release MLX bundles beside the direct kernel checks in `meter`. The baseline app package and Steel generator use different resolved revisions.
3. Use the ten source files named in `ff_evidence.py` from the first-read tree for `sourcedayp`. For `sourcedayj`, use the earlier tree from the 107-trial archive. The public research commits are `8da7795` and `343495e` respectively. Build both with their own `build.sh`. Copy the current first-read scripts to `ff`. Run each of the commands below from `pbench` in the same mutually exclusive benchmark queue.

```sh
for build in dayff daypanel dayviews daytrim; do
    cp -cR sourcedayp "source$build"
    python3 -I -B -S ff/ff_speed.py "source$build"
    python3 -I -B -S ff/ff_memory.py "source$build"
    case "$build" in
        daypanel) python3 -I -B -S ff/ff_panels.py "source$build" ;;
        dayviews|daytrim) python3 -I -B -S ff/ff_views.py "source$build" ;;
    esac
    if test "$build" = daytrim; then
        python3 -I -B -S ff/ff_trim.py "source$build"
    fi
    bash "source$build/build.sh" "$build"
done
for w in 5376 5632; do
    OS_FF_GATE=$w OS_TILES_DIR="$PWD/fastdaytrim" meter/checkdaytrim >"ff/check-$w.log"
done
```

The direct tests check real matrix dimensions. `ff_cpu.cpp` is a separate CPU math comparison with a deterministic synthetic input. Mode 0 uses Accelerate SGEMM. Mode 1 uses BNNS with Float32 operands. Modes 2 and 3 use BF16 inputs with Float32 and BF16 outputs respectively. A difference count of −1 means no Float32 output was available. `ff_probe.py` times five layers on the screening document and omits the first from the median. These diagnostics never enter the requested latency or peak comparison.

### Run the comparison

Use the sibling `qwen` directory containing the pinned profile, tokenizer and benchmark dependencies. The runner expects `OSCILLA_MODEL_DIR` to be the absolute path to `profile`, `FF_CUTOFF` to be a Unix time before the host release window, and `BUCKET` to identify the isolated result bucket. Use a new empty `results/ff` directory. Only compact synthetic outcomes, hashes and numeric counters belong in shared storage.

Run `python3 -I -B -S ../pbench/ff/ff_run.py` with successive actions. Start with `init` and the `tune:LENGTH:original` and `tune:LENGTH:prior` controls. Register each candidate with `register:LENGTH:MODE:NAME=VALUE:...`. The two selected configurations use these arguments.

```text
register:8192:daytrim-attnrectc-1472:OS_FF_SPEED=split:OS_FF_GATE=5376:OS_FF_DOWN=2496
register:32704:daytrim-attnclip-768:OS_FF_SPEED=pair:OS_FF_TAIL_BLOCKS=3:OS_FF_DELAY_DOWN=1:OS_FF_RESIDUAL=1:OS_FF_SCRATCH_MIB=112
```

Screen each with `tune:LENGTH:MODE`. Use `select:LENGTH:MODE` once per length before any fresh documents and preserve the resulting full plan digest. Then run `confirm:8192 export confirm:32704 export`. Only rerun with the same plan and files. The runner checks the binary, generated Metal sources, settings and previous records before resuming.

Each fresh document uses a new seed and the same prepared IDs across three separate processes. The order varies by document. The cache diagnostic uses a separate instrumented build and synthetic routing prompt. A mismatch must stop promotion. A shared wrong answer counts as a wrong answer for all three methods.

## Matrix multiplication comparison

See the [results and limitations](../../docs/prefill/mm/README.md). All commands below assume the same research revision.

### Replay the archived results

Run from the repository root with Python 3.11 or newer. These checks read the compact archives and source files. They do not need AWS, a checkpoint, Metal or a compiler.

```sh
set -eu
tools=scripts/first_read
study=docs/prefill/mm
prior=docs/prefill/ff
pin=$(cat "$study/plans.sha256")
python3 -I -B -S "$tools/mm_run.py" verify "$study" --require-complete --plans-sha256 "$pin"
python3 -I -B -S "$tools/mm_check.py" "$study" --ff "$prior" --plans-sha256 "$pin"
python3 -I -B -S "$tools/mm_evidence.py" "$study"
python3 -I -B -S "$tools/mm_test.py" "$study" "$prior" "$pin"
```

The first replay uses the feed-forward verifier with the new prompt seeds and prior build identities. The second recomputes scores, memory peaks and timing independently. It requires the prior experiment's plan digest and rejects changes to either control. The diagnostic replay regenerates the staged source files in memory and checks the published hashes and numerical summaries. The last command tests both replays against altered records. A successful replay certifies the checks that were run. Read the timing and memory decisions separately.

### Recreate the experimental builds

Start in the isolated M4 workspace described [above](#rebuild-in-an-isolated-m4-benchmark-workspace). Use the exact prior control artifacts with their original verified `results/ff` archive. A rebuilt executable with a different digest needs a new control campaign. Copy the current first-read scripts to `pbench/mm`. Run from `pbench` inside the same exclusive benchmark queue.

```sh
set -eu
build_matrix_variant() {
    tag=$1
    script=$2
    shift 2
    test ! -e "source$tag"
    cp -cR sourcedaytrim "source$tag"
    python3 -I -B -S "mm/mm_$script.py" "source$tag" "$@"
    bash "source$tag/build.sh" "$tag"
}
build_matrix_variant daymm gpu
build_matrix_variant daymmbank bank
build_matrix_variant daymmready ready
build_matrix_variant daymmtt tt --gate --pair
build_matrix_variant daymmttb tt --pair
for layout in panel rows shuffle; do
    build_matrix_variant "daymm$layout" direct --layout "$layout"
done
clang++ -std=c++17 -O3 mm/mm_cpu.cpp -framework Accelerate -o mm/mm_cpu
mm/mm_cpu > mm/cpu.jsonl
for width in 5376 5440 5632; do
    src=daymm
    if test "$width" = 5632; then src=daymmttb; fi
    OS_FF_GATE="$width" OS_TILES_DIR="$PWD/fast$src" "meter/check$src" > "mm/width-$width.log"
done
for tag in daymm daymmbank daymmready daymmwide daymmwideb daymmttbwide; do
    case "$tag" in
        *wide*) alias_name=$tag; src=${tag%wide*} ;;
        *) alias_name=${tag}warm; src=$tag ;;
    esac
    for suffix in "" diag; do
        ln -s "$src$suffix" "$alias_name$suffix"
    done
done
```

The aliases give repeated runs and alternative column counts unique IDs. The binaries remain identical. Each process starts with an empty prompt cache. The isolated GPU tests use the original projection widths. The additional width checks test the gate split, paired outputs and activation at each listed width. The full model comparisons cover the changes to the down projection.

### Run a new matrix comparison

Use the same environment and a new `results/mm` directory. In `qwen`, call `python3 -I -B -S ../pbench/mm/mm_run.py` with the actions described in the feed-forward comparison. Run `init` once. Screen the original and prior controls first. For each additional mode, use `register` with the flags from [plans.json](../../docs/prefill/mm/plans.json) and then `tune`. Keep all screening attempts. Take the six layer profiles with `ff_probe.py --mm 6` and the tags in `mm_evidence.py`, using the prior 32K flags. The first layer is excluded from the median.

Select one candidate per length before measuring the first fresh document. Save the final canonical list digest from `select`. It differs from a hash of the pretty-printed file. Run `confirm:8192 export confirm:32704 export` and replay with that digest. From `pbench`, use `mm_evidence.py ../results/mm --collect` for the compact diagnostics and save the output of `mm_check.py ../results/mm --ff ../results/ff --plans-sha256 "$pin"` as `../results/mm/independent.json`. Preserve the original numerical controls, including their errors, throughout the comparison.

## CPU and GPU synchronization

This experiment keeps the matrix widths, precision, chunk boundaries and cache policy from the fastest previous build at each length. It varies the timing of computation and how the results are joined. The [matrix comparison](../../docs/prefill/mm/README.md) provides the two controls. The [scheduling report](../../docs/prefill/sync/README.md) has the results.

### Check the archived experiment

From the research branch root with Python 3.11 or newer, run the following commands. These replays require no checkpoint, compiler or Apple hardware.

```sh
set -eu
tools=scripts/first_read
study=docs/prefill/sync
mm=docs/prefill/mm
ff=docs/prefill/ff
pin=$(cat "$study/plans.sha256")
python3 -I -B -S "$tools/sync_run.py" verify "$study" --require-complete --plans-sha256 "$pin"
python3 -I -B -S "$tools/sync_check.py" "$study" --mm "$mm" --ff "$ff" --plans-sha256 "$pin"
python3 -I -B -S "$tools/sync_test.py" "$study" "$mm" "$ff" "$pin"
python3 -I -B -S "$tools/sync_evidence.py" "$study"
```

The independent checker verifies the identities of the control programs and rejects reuse of any of the previous 16 fresh prompts. It recomputes the timing, peak and quality decisions. The tests alter records in memory. The source replay reconstructs each staged build from its baseline and compares file hashes, executable identities, screening decisions, recorded numerical checks and layer medians. A valid replay can report a missed target.

### Rebuild in the single M4 queue

Continue from the [matrix setup](#recreate-the-experimental-builds). Keep the two complete prior archives and original control executables. Copy the matrix script folder to `pbench/sync` and include the updated `ff_run.py`, `ff_probe.py`, `ff_verify.py` and all `sync_*.py` files from this revision. The input to the 8K changes is `sourcedaytrim`. The 32K changes use `sourcedaymmttb` with its transposed activation inputs. The experiment needs a new `results/sync` directory. Use the original exclusive lock and the same pinned model and environment throughout. In `qwen`, run the initial controls.

```sh
python3 -I -B -S ../pbench/sync/sync_run.py init tune:8192:original tune:8192:prior export tune:32704:original tune:32704:prior export
```

From `pbench`, build each candidate once from a fresh source copy. The short builds also run direct numerical tests with the measured gate and down widths.

```sh
set -eu
for variant in q f l lb lq lf s sb; do
    tag=daysync$variant
    src=source$tag
    test ! -e "$src"
    case "$variant" in
        s|sb) cp -cR sourcedaytrim "$src" ;;
        *) cp -cR sourcedaymmttb "$src" ;;
    esac
    case "$variant" in
        l|lq|lf) python3 -I -B -S sync/sync_long.py "$src" ;;
        lb) python3 -I -B -S sync/sync_long.py "$src" --late-gpu ;;
        s) python3 -I -B -S sync/sync_short.py "$src" ;;
        sb) python3 -I -B -S sync/sync_short.py "$src" --joins-only ;;
    esac
    case "$variant" in
        q|lq) python3 -I -B -S sync/sync_state.py "$src" ;;
        f|lf) python3 -I -B -S sync/sync_state.py "$src" --front ;;
    esac
    case "$variant" in
        s|sb) OS_FF_GATE=5376 OS_FF_DOWN=2496 bash "$src/build.sh" "$tag" ;;
        *) bash "$src/build.sh" "$tag" ;;
    esac
done
```

Run six-layer diagnostics separately from full reads in `qwen`. Use `ff_probe.py --sync 6` with the profile labels and build names in `sync_evidence.py`. The opening and closing controls use `daymmttb`. Supply each build with the `attnclip-768` suffix and the identical 32K environment below. The median excludes the first layer. Labels describe host intervals and may include work in flight on the other processor.

```sh
set -eu
runner=../pbench/sync/sync_run.py
short=OS_FF_SPEED=split:OS_FF_GATE=5376:OS_FF_DOWN=2496
long=OS_FF_SPEED=pair:OS_FF_TAIL_BLOCKS=3:OS_FF_DELAY_DOWN=1:OS_FF_RESIDUAL=1:OS_FF_SCRATCH_MIB=112
for variant in s sb q f l lb lq lf; do
    case "$variant" in
        s|sb) mode=8192:daysync$variant-attnrectc-1472; flags=$short ;;
        *) mode=32704:daysync$variant-attnclip-768; flags=$long ;;
    esac
    python3 -I -B -S "$runner" "register:$mode:$flags" "tune:$mode" export
done
python3 -I -B -S ../pbench/sync/sync_select.py
```

Selection uses the lowest screening time among matching candidates under 12 GiB, with peak and name as tiebreakers. The previous controls remain in every comparison. Record the joint digest from `selection.json` before confirming. Run `sync_run.py confirm:8192 export confirm:32704 export`. Check against the recorded digest. Save the output of `sync_check.py` as `independent.json` and run `sync_evidence.py ../results/sync --collect` from `pbench`. The diagnostics and synthetic measurements can then be replayed with the commands above.
