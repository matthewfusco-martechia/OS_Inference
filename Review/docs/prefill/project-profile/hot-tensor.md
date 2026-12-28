# M5 Pro cooperative tensor accumulation experiment

Can the destination stay in a cooperative tensor across the K loop
without changing any FP32 results? The pinned projection and historical
attention sources share the same 16 × 32 × 16 multiply-accumulate helper.
It copies the destination in and out of two 16-column fragments on each
step. The compiler may already remove those copies. This experiment tests
whether explicitly keeping a destination alive changes completed command
times under unusually favorable operand reuse.

## Registered design

Each group of 128 threads processes four independent tiles, one per SIMD
group. Each of eight seeded fixtures supplies two different 16-channel
panels. The shader reads both before the reduction loop and reuses them
in order until it has accumulated K terms. Both arms use the same input
mapping, K order, number of independent FP32 accumulators and final
stores. The helper arm uses the installed helper verbatim. The persistent
arm reuses cooperative tensor objects and keeps each destination alive
until its final store. Register placement, spilling and compiler
elimination of copies are unknown.

| Case | SIMD output | K | Tiles | Useful operations per dispatch |
| --- | --- | ---: | ---: | ---: |
| Projection | 16 × 64 | 5,120 | 8,192 | 85,899,345,920 |
| Down | 16 × 64 | 17,408 | 2,048 | 73,014,444,032 |
| QK | 16 × 32 | 128 | 8,192 | 1,073,741,824 |
| PV | 16 × 128 | 32 | 4,096 | 536,870,912 |
| Long QK proxy | 16 × 32 | 4,096 | 16,384 | 68,719,476,736 |
| Long PV proxy | 16 × 128 | 4,096 | 4,096 | 68,719,476,736 |

Count two operations per multiply-accumulate. The left operand is FP32
for PV and BF16 otherwise. The right operand is BF16, transposed for
projections and QK. The two long proxies amortize dispatch and stores.
Their reductions extend far beyond a real attention block and omit the
score resets, online softmax, output rescaling and synchronization of the
actual attention loop. The shorter cases pay for a full output write and
a separate command. Neither scenario executes model inference.

Every call overwrites a NaN-filled output and compares every FP32 word.
The first untimed pair uses multiples of 1/8. Each partial sum in units
of 1/64 is bounded by 49 × 17,408, so integer arithmetic gives an exact
CPU reference. Replay independently derives the reference digests. The
second pair uses mixed exponents. Here the finite helper result is the
bitwise reference and its digest is recorded. The host checks all tiles,
including the repetitions, before preparing the next command. CPU replay
cannot rederive mixed GPU rounding from the digests alone.

A denotes the helper, B the persistent version. The timed order on the
same mixed inputs is AB BA BA AB BA AB AB BA. One run contains 96 timed
commands and 24 validation calls, checking 796,917,760 FP32 words. The
primary duration is the interval between a completed command's Metal
timestamps. Host time covers command preparation, submission and wait.
Poisoning and verification occur outside both intervals. The measured
commands include input access and output stores. There are no device
counter, bandwidth or memory residency claims.

## Reproduction

Use the [private pbench setup](README.md). Set `SRC` to the checkout's
`scripts/first_read` and `HOT` to a fresh private directory. The stager
reads only the installed `sourcem5attnl` packed and resident Swift headers.
It checks both hashes and the identical fragment helper. The expected
stage digest is
`b5ea652f3f8bf8c82e6d0127898be506aa654950835bbfd37817f1fb50427754`.
The generated Metal remains private. No native model source is written.

```sh
python3 -I -B -S "$SRC/project_hot_test.py"
python3 -I -B -S "$SRC/project_hot_stage.py" "$HOT"
bash "$HOT/build.sh"
PIN=$(python3 -I -B -S "$SRC/project_hot_run.py" "$HOT" --init)
```

Retain the printed plan digest before the device attempt. The plan binds
the standalone host, source hashes, shapes, trial order and decision rule.
Launch once on the idle 48 GiB M5 Pro under both normal queue guards.
Metal compilation occurs inside the host before the timed calls. Preserve
a failed attempt and start over in a fresh folder if necessary.

```sh
python3 -I -B -S "$SRC/project_hot_run.py" "$HOT" --pin "$PIN" --run
python3 -I -B -S "$SRC/project_hot_run.py" "$HOT" --pin "$PIN"
```

The final command needs just the scripts, digest and `HOT/records`.
Replay checks the clock and power endpoints, exact trial coverage, CPU
reference digests, order and timing consistency. A failed equality check
aborts the host before a complete record can be accepted.

## Decision rule

A shape warrants a real-operand follow-up only when the persistent
version reduces median GPU duration by at least 3% and wins at least
six of eight pairs, with every shape passing exactness. The rule screens
for a local effect within one launch. It provides no statistical guarantee.

For each method, divide the [verified useful counts](throughput.md) by
their corresponding median rates and sum the implied arithmetic seconds.
The ratio of total work to those seconds gives a weighted rate. Report
both attention scenarios independently. The optimistic whole-request
minimum assumes there is zero other work. The more demanding comparison
keeps the smaller measured fixed-cost estimate from the two overlap
assignments. Falling short means these tested implementations have not
demonstrated the required throughput even at high reuse. Clearing a
threshold only justifies further work on packed operands, the real
attention loop and complete aligned requests. The results cannot establish
a hardware ceiling, an engine speedup or exact prediction and cache parity.
