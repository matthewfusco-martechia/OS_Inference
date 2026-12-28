# Isolate the 16K BF16 decode merge

**One model-free screen.** The command on the aligned Qwen3-14B checkpoint
defaults to 16-bit KV. It runs the dense two-pass SDPA path at 16K. The
separate packed-history GQA5 and fresh-prompt experiments cannot explain the
cost of this merge. The target is the ordinary writing-speed comparison,
unchanged at 0.97 times MLX on both required prompts.

## Hypothesis and limit

The supplied 16K medians of 24.343 and 25.142 IDs/s imply a target of
24.38774 IDs/s if the latter stays fixed. That is 75.36 microseconds less
per generated step, or 1.88 microseconds per layer over 40 layers. Prior
aligned [comparisons](../../docs/prefill/project-cycle/MEASUREMENTS.md)
passed at ratios 0.975 and 0.987. The actual gap may reflect host variation.
This calculation sizes a falsifier. It does not estimate a measured stage time.

The pinned native host at a21dc7f dispatches BF16 pass two with one
1,024-thread group per query head. It serializes four FP32 transposes
through one 32-by-32 tile. Each channel needs a barrier after writing, and
another before reusing storage. Allocate four distinct 32-by-33 tiles and
write all four channels before one shared barrier. Each destination lane
still receives the same ordered 32 values, with the same max, exponential,
partition weights, reduction, division and BF16 cast. The extra column
changes the store stride. Scratch increases from 4,096 to 16,896 bytes per
threadgroup. Lower occupancy or spills could erase any advantage.

## Predeclared procedure

Stock source anchors in the native repository are
Apps/BaselineBench/Sources/oscilla/Command.swift (36, 93–116),
OscillaSessionKit/PromptReader.swift (131–136, 189), Sources/OscillaEngine/Engine.cpp
(154–181), Metal/MetalBackend.mm (42–62, 142–181, 286–304, 364–371)
and Sources/OscillaKernels/Metal/Attention.metal.swift (130–305).
The [stager](stage.py) checks 18 files, reconstructs KernelSource.all and
appends LongContext.hpp as the stock relaxed library does. The isolated
candidate uses the same prelude, scalar types, MSL 3.1, relaxed math,
OSCILLA_SDPA_TK4 and merge body except the transpose. The generated
opt-in.diff is **unused** by this screen. Leave the ordinary build intact.

1. Run one seeded synthetic sequence on the 48 GiB M5 Pro. The first ID
   comes from prefill. For every remaining step, the original BF16 first
   pass visits the active keys through length 16,385 to 16,447 inclusive,
   using head-major K/V, physical pitch 17,664, 8 KV heads, 40 queries,
   D=128, scale 1/sqrt(128), no mask and row base zero. The actual partition
   selector must choose 256. Check all BF16 partials and FP32 sums/maxima
   for finiteness, and require positive sums. Keep this work outside timing.
2. Run the stock merge once per position as the finite reference. Warm each
   arm once. Measure eight pairs at each position, using S for stock and P
   for planes, in order SP PS PS SP PS SP SP PS. One measured command repeats
   the merge 40 times with identical inputs and distinct poisoned outputs.
   Check each completed command's GPU interval, host interval, guard bytes
   and all BF16 output bits. The warmed and measured commands compare
   232,243,200 words. Hash the three active input arrays before and after
   each position and reject any change. A command failure, missing sample,
   changed source, numerical difference, unsupported device or swap-out
   stops the attempt. Preserve any failure and never repeat a started trial.
3. At each position take separate medians of the eight completed GPU batch
   durations per arm. Average their differences across the 63 positions.
   Require **at least 100 microseconds saved per 40 dispatches** (2.5 per
   merge), 378/504 strict paired wins, positive median paired savings for
   each first-arm order and a positive average after omitting any position.
   Keep negative results. Warm repeated partials favor cache residency.
   The isolated command does not measure launch latency, real states,
   40 independent layers, power efficiency or end-to-end generation.
4. Only a pass warrants a separately registered, disposable opt-in build.
   The diff targets the ordinary aligned 14B M5 Pro BF16, 256-partition
   path with no shared project. Other routes keep the stock merge. Do not
   change MLX, fixtures, limits, token delivery, memory accounting, clocks,
   scripts or pair selection. Check all 450, 64 and 64 greedy IDs against
   the matching fresh controls, active-state parity and the original live
   follow-up. Stop at the first discrepancy. Require the full original
   [Mac acceptance gate](../../docs/prefill/project-cycle/README.md#standard-mac-comparison)
   in five alternating pairs per workload. Report 32K and all failures.
   The host must retain the stock fallback even after a microbenchmark win.

## Reproduce

From the coordinator, with E pointing to a clean native a21dc7f checkout,
the following commands perform CPU checks and print the stage hash only.

~~~bash
R="$PWD/Research/ProjectStandardDecode"
E="$PWD/../project-interactive-check"
python3 -I -B -S "$R/test_screen.py" --engine "$E"
python3 -I -B -S "$R/stage.py" --engine "$E"
~~~

Expected SHA-256 is
7663f3674cc32a4ad1925ab64f1f7b6d29141c9cb2519a9f5ea3be07d09bfb55.
Only the coordinator stages a fresh private directory D, builds and runs
on the single exclusive queue. The launcher supplies OS_CORE_QUEUE and
OS_LOCAL_M5_QUEUE. No model folder is required. The run times out at 120 s.

~~~bash
python3 -I -B -S "$R/stage.py" --engine "$E" --out "$D"
bash "$LOCK" bash "$D/build.sh"
PIN=$(python3 -I -B -S "$R/screen.py" init "$D")
bash "$LOCK" python3 -I -B -S "$R/screen.py" run "$D" --pin "$PIN"
# Save the printed evidence digest separately as SHA.
python3 -I -B -S "$R/screen.py" replay "$D" --pin "$PIN" --evidence "$SHA"
~~~

Offline replay needs the three original files in D/records and these scripts.
It checks stage and binary identity in the registration, digests of the
records, coverage, order, clocks, thresholds, AC endpoint and swap receipts.
It cannot independently recompute GPU arithmetic or attest to the device.
No change to the aligned comparison follows from a kernel-only result.
