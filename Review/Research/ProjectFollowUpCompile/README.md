# Localizing the first 26-row follow-up

The [aligned miss](../../docs/prefill/project-cycle2/aligned/verified.json) stays recorded at **424.070541 ms**. The strict first non-whitespace text requirement is below 300 ms. Saving exactly 124.070541 ms would still miss. This diagnostic asks whether first-use MLX Metal work can account for at least **124,070,542 ns** of observed variation. It gives no new pass, release authorization, speedup or tail-rate estimate.

## Why measure this

[The earlier phase study](../ProjectFollowUpReview/README.md) measured 665.871, 202.251 and 199.036 ms in three fresh processes. The two instrumented calls spent 661.093 and 194.714 ms in the existing prediction evaluation and scalar read. Both retained 16,388 IDs, used the same 17,664-row BF16 cache and returned the exact single answer ID. That interval includes lazy dispatch. The [26-row attention-only screen](../ProjectShortLogits/README.md) recovered 4.80 ms over 40 synthetic dispatches. That result alone cannot explain the variation.

MLX Swift 7ede4fd6, under Source/Cmlx/mlx/mlx/backend/metal, predicts a distinct first use on the registered M5 Pro.

* quantized.cpp lines 89–99, 852–883, 1179–1215 and 1906–1915 select between vector, split-K and NAX products. For contiguous unbatched transposed weights at 26 rows, Q, O and down have 160 nominal column tiles and split 3 reduced to 2. K and V have 32 tiles and split 16. Gate, up and the vocabulary head have at least 544 tiles, falling through to NAX with a 32-row tile. The preceding 2,048/2,047-row prompt products can use 64-row NAX. The one-row handoff uses vector products. The split factor is a runtime argument. Splits 2 and 16 can use the same library.
* jit_kernels.cpp lines 641, 1052, 1288 and 1404 build libraries by name. device.cpp lines 826–920 double-check cached libraries and pipeline states, build on a miss and retain them in the process until removal or destruction. scaled_dot_product_attention.cpp lines 264–331 keys attention pipelines by alignment and other flags. The final 2,047 × 16,383 chunk and 26 × 16,414 follow-up are both unaligned on Q and K, so a new attention specialization is not guaranteed.
* These are predictions. The recorded requests and pipeline creations distinguish families and lifetimes. They cannot prove an exact split count per layer or tell whether a driver cache hit occurred. A call to create a library can stall on compilation, cache lookup, I/O or scheduling.

## Source and CPU checks

Run from project-cycle2 with Python 3.10+.

```sh
R=Research/ProjectFollowUpCompile
python3 -I -B -S "$R/test_follow.py" -v
python3 -I -B -S "$R/follow.py" dry
```

The tests use synthetic Metal clocks on sealed earlier host observations. The source-only test is optional without the pinned sibling. Dry requires the public source checkout under ../project-interactive-check/Apps/BaselineBench/.build/xcode/SourcePackages/checkouts. It does not read a checkpoint, run a compiler, stage files or prove a successful build. [stage.py](stage.py) binds 1,667 non-hidden files in Package.swift and Source/Cmlx to ad906f823b3c86e26f5c1f3fa79fe5a97a9af775bf2b0f552796fd1335544a1a. The generated package and Swift source inventory, excluding the machine-local module map, must be 42be66cd997e7d00b5c356685c31a9444773ffa3ed477cba1be137144a8d0211.

## Optional physical run under the exclusive queue

Use the registered AC host, approved Python, existing lock wrapper, original aligned standard model and a new physical slot. Preserve the plan pin printed by build before collecting. No setup requests, shader priming, driver cache manipulation, repeated slots or extra prompt variants.

```sh
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
R=Research/ProjectFollowUpCompile/follow.py
SLOT=follow-compile-02
bash "$LOCK" "$PY" -I -B -S "$R" build "$SLOT"
# Set PIN to the printed SHA-256 of data/plan.json.
bash "$LOCK" "$PY" -I -B -S "$R" collect "$SLOT" --pin "$PIN" --model "$STANDARD_MODEL"
# Set EVIDENCE to evidence_sha256 from that successful collection.
"$PY" -I -B -S "$R" replay ".build/$SLOT/data" --pin "$PIN" --evidence "$EVIDENCE"
```

**Preserve the first failed build.** Slot 01 stopped before registration or model execution. The verifier expected the classic SwiftPM object path. The active toolchain uses Swift Build. Its Release link list and dependency files identified 195 Cmlx objects and distinguished the instrumented Metal file from two other files named `device.cpp`. The revised check accepts exactly one supported layout. It rejects missing, duplicated or misattributed objects. Use the new slot for the first timed attempt.

The pinned sibling retains a merged Release Cmlx.o. Build makes a disposable local-only Swift package using the original Cmlx target and public file contents. Only the scratch copy of device.cpp gains timing hooks. SwiftPM builds Release with four jobs and NDEBUG. The diagnostic links those objects instead of Cmlx.o, the other 21 original objects, three stock bundles and the earlier phase stamps. The build needs a Swift 6.3-compatible Xcode and the existing Release inventory. The package has no external dependencies. This is a different binary with possible code-generation and scheduling effects. Never substitute it for the stock executable. Archive only plan.json, rows.jsonl and seal.sha256 from data, never the scratch package, objects, bundles, machine paths or binaries.

The frozen earlier collector supplies the exact two-turn command, AC/host/lock checks, 120-second per-child deadline on the power-check cadence, checkpoint and fixture hashes, no boundary swap-out increase, prompt and answer digests, ID lists, reuse, allocation and phase checks. Three separate launches run first diagnostic, unmodified stock and last diagnostic. The first observation is never discarded. All three start a new process. Earlier host activity, model-file hashing and preceding launches can warm OS caches. No process is asserted to start with cold driver or file caches. A started slot cannot be collected again. Preserve attempt markers, terminal errors and partial rows on interruption. Only a complete seal is replayable.

## Interpreting the trace

[Trace.h](Trace.h) uses public CPU clocks and the existing MLX command-buffer completion handler. It adds no Metal work, synchronization, buffer retention or callbacks. The original CLI clock starts before the template. Recording starts on that clock and results serialize only after both native returns. Initialization and the initial document remain separately charged. No time is subtracted from first text.

* Requests and pipeline counts use rows for initialization, first turn and follow-up. The seven columns follow the plan's families. Calls contain turn, operation, family, start and end in ns. Initialization offsets are relative to the initial turn, other offsets to their respective turns. Commands contain completion status, dispatch count, submission, GPU start, GPU end and callback ns relative to follow-up start. A pending record has six zeros.
* Replay clips setup and GPU intervals to the original graph-to-predicted clock. The source-builder interval includes the nested source API call. Union arithmetic counts it once. The uncovered amount equals the union of setup and GPU intervals minus GPU interval union. A second measure excludes source assembly. MLX command spans can include waits. CPU/GPU overlap is observable here, while causal dependencies, independent traffic, native post-answer work and physical utilization are outside that inference.
* Missing or incompatible GPU clocks on dispatched work, pending completions, no overlapping GPU interval or unconfirmed families leave the threshold result null. Zero-dispatch buffers with no GPU timestamps are counted separately. A failed command or invalid host identity, asset, result or timeline rejects the study.
* Require the first diagnostic to miss, the last to clear 300 ms, and **both** the first-minus-last visible difference and the difference in uncovered initialization calls to reach 124,070,542 ns. Only then investigate exact pipeline lifetime or earlier preparation while charging startup, first turn and follow-up. Check the unchanged middle result and the larger actual first-run excess separately. Even a positive observation establishes a timing opportunity only. A miss or missing clocks leaves the original cause unresolved.
