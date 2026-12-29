# One BF16 K/V load for five query heads

**Retain the standard decoder.** The [device replay](../../docs/prefill/project-cycle2/evidence/g5-01/verified.json) matched 59,686,502,400 BF16 and 928,972,800 FP32 words. Sharing the pass across five heads took 11.468 ms against 11.117 ms per measured section. Only 7 of 504 pairs improved and none of the 63 position medians improved. The 3.15% penalty rules out the proposed engine trial. The isolated pass cannot establish end-to-end generation speed.

This is an isolated M5 Pro experiment for **standard 16K generation after the first ID**. A positive result would justify a new paired engine trial. The prompt reader and the 424.07 ms follow-up do not run this decoder while producing their first text. This change offers zero direct credit toward either first-read goal.

## Why this operator

The [per-operation arithmetic sensitivity](../ProjectArithmeticRates/README.md) still misses 30% at 8K and 32K after removing all overhead. It does not establish a hardware peak. [Device tensors](../ProjectDeviceMatrix/README.md) and the [square descriptor](../ProjectSquare/README.md) did not establish faster products. [Delayed affine scaling](../ProjectExactCodes/README.md) and [small-product elision](../ProjectFFNSkip/README.md) have exactness counterexamples. The [two merge screens](../../docs/prefill/project-cycle2/README.md) concern the second attention pass. The later shuffle engine lost two of six comparisons. The 26-row prompt optimization [missed its gate](../ProjectShortLogits/README.md). Those controls stay frozen.

The [aligned comparison](../../docs/prefill/project-cycle2/aligned/verified.json) measured 24.3432373 versus 25.1423549 tokens/s, ratio 0.968216. Holding MLX fixed, the gap to 0.97 is **75.54 µs per decode step**. This small gap may reflect run variation. The proposed screen targets at least 600 µs across 40 layer-equivalents to warrant another physical comparison.

At native revision `a21dc7fac2ce96e5e376af82a3367e11bbeb2167`:

* Engine.cpp submits positions 16,384–16,446 after the first prediction. MetalBackend.mm sets count to position plus one and dispatches stock `sdpa_two_pass_1_d128_bf16` in the 16-bit cache path. The M5 s partition has 256 blocks. Each threadgroup uses five SIMD groups, one per query head sharing a single KV head.
* AttentionRows.metal.swift already defines a K/V-sharing template, instantiated for G=2. The candidate appends one additional explicit instantiation for **G=5, MT=1** to the unchanged stock library and supplies the extra row-count argument 1. Each threadgroup has one SIMD group and five independent accumulators per lane. No kernel body is edited. Stock pass two follows each first pass. Both use the original relaxed MSL 3.1 options with OSCILLA_SDPA_TK4. Multirow variants have changed words under this compiler mode. Stable source order alone cannot establish parity.
* For block b both arms visit b, b+256 and so on while below the active count. Each block has sixteen groups of four keys. The first 1–63 blocks also have a scalar tail. Every update keeps the original per-lane score, SIMD sum, maximum, exponentials, FP32 numerator and denominator, and BF16 partial cast. The word checks below are mandatory.
* Per 40 layers, stock logical K/V references are `40 × 8 × 128 × 2 × 2 × 5 × n` bytes. Conservatively charging all five references on the scalar tail, G=5 replaces `5 × n` by `16384 + 5 × (n − 16384)`. The difference is 10 GiB at every position. The compiler can coalesce stock reads. Cache locality, conversions, occupancy and register pressure may erase the benefit. No measured DRAM or bandwidth saving is implied.

## Preregistered checks

The device host creates 40 disjoint deterministic query and K/V slices with 17,664 rows of physical pitch. Layer zero reproduces all **252** [previous stock witnesses](../../docs/prefill/project-cycle2/evidence/merge-01/data/records/samples.json) for BF16 partials, FP32 sums and maxima and the final BF16 output. Other layers continue the synthetic input streams. Combined requested Metal buffers occupy 3,111,731,456 bytes excluding runtime allocations.

At each of 63 positions one reference command precedes two warmups and eight AB/BA pairs. The 40-layer command includes both attention passes and a completion wait. Only the first pipeline and its argument/geometry change. Separate rows of output storage retain intermediate results for inspection. The arrays are poisoned, bounded by guards, compared across all planes after every command and excluded from timing during inspection. Reference words must be finite. Replaying a complete screen checks 25,200 stock first-pass dispatches, 22,680 grouped ones and 47,880 stock merges. That entails 59,686,502,400 BF16 and 928,972,800 FP32 comparisons including warmups.

Each command reports actual arm and start/end offsets in two domains. Metal times are relative to the first GPU start. Host times are relative to the section around the complete loop. Only same-clock intervals are subtracted. Replay verifies ordered non-overlapping completed commands, host containment by duration, the effective section length, geometry, dispatch totals and separate process wall and monotonic clocks. CPU validation, warmups and other untimed work remain visible in the section total. Repeated attention lacks the interleaved projections, queue behavior and value distribution of an actual reader.

Compare the sums of the per-position GPU medians, with eight measurements per arm per position. Advance only with exact state and output, a mean median difference of at least **600 µs** per 40-layer batch, at least **5%** reduction, at least **378/504** faster pairs, positive median paired saving in both orders, and positive mean improvement after omitting any one position. Stop on any mismatch, unsafe process, missed threshold or unavailable specialization. No release action follows.

## CPU reproduction

From the project-cycle2 root, only the last test needs the pinned sibling native source. The first command prints the arithmetic and control decision inputs as canonical JSON with SHA-256 `c5be32799f3741a49e9d437112f4468a7bddfa77121b5bac37ed81113461ddd2`.

~~~sh
R="$PWD/Research/ProjectCriticalPath"
python3 -I -B -S "$R/stage.py"
python3 -I -B -S "$R/test_probe.py" -v
python3 -I -B -S "$R/test_probe.py" --engine ../project-interactive-check -v
~~~

Portable dependencies are the three source files stage.py, body.mm and screen.py, [ProjectStandardDecode](../ProjectStandardDecode/README.md) stage.py, probe.mm and screen.py, the aligned verified.json and merge-01 samples.json linked above. No SDK or binary is needed for replay.

## Single private device slot

Only the exclusive queue owner may build or run. Use a fresh private D, leave .build in place and keep PIN, STAMP, logs and reports outside D. The existing queue launcher supplies OS_CORE_QUEUE=1 and OS_LOCAL_M5_QUEUE=1. No checkpoint is accessed. Verify the staged digest equals `bad022f0cd00b7b14449a6c5c252b90ce74b7c0146f1040a215f8aa7dcca62b6`.

~~~sh
D="$PWD/.build/g5-pass1-01"
python3 -I -B -S "$R/stage.py" --engine ../project-interactive-check --out "$D"
bash "$LOCK" bash "$D/build.sh"
PIN=$(python3 -I -B -S "$R/screen.py" init "$D")
printf '%s\n' "$PIN"
bash "$LOCK" env OS_CRITICAL_PASS1=1 python3 -I -B -S "$R/screen.py" run "$D" --pin "$PIN"
~~~

The command requires a 48 GiB M5 Pro on AC. Power and swap counts must agree across the 240-second process deadline. The first attempt consumes the slot. Save the returned evidence digest as STAMP. Only records/{plan.json,samples.json,clock.json} are required to replay a sealed outcome.

~~~sh
python3 -I -B -S "$R/screen.py" replay "$D" --pin "$PIN" --evidence "$STAMP"
~~~

The first differing command stops further measurements after comparing all 40 layers across every plane. The private slot retains eight failure files, indexed by plane then bank (0 reference, 1 trial), including guards. The receipt records both hashes, every affected layer/head, word counts, first differing words and 256-bit partition masks in eight low-to-high UInt32 values. The output mask uses one bit. Replay checks these compact records, while collection checks the private files. A mismatch or process failure has nonzero replay status. A valid timing loss returns a negative eligibility flag. Guard errors or an interrupted collection may leave an incomplete slot. Retain it as failed and do not rerun.

The stage emits an **unapplied** opt-in.diff for later review. It keeps stock routing on unsupported profiles and dimensions. Do not apply it in this study. An actual reader trial would additionally need symmetric pipeline preparation, dispatch and fallback proof, unchanged active KV and all IDs, ordinary control parity, and the original full-request gates.
