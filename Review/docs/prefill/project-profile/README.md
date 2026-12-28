# M5 Pro first-read measurement and residual stores

This is a private research build recipe. The application, public runtime and
installed research executables stay unchanged. The two questions are where the
installed prompt routes spend time and whether adding a residual directly to
the projection store reduces the wait for a fresh document.

## Inputs and controls

Use the provisioned M5 Pro host with the same Qwen3-14B affine4 checkpoint,
group size 64, 4× YaRN, four-bit key and value cache and 64 greedy predictions.
Keep the model selected through `OSCILLA_MODEL_DIR`. From private `pbench`,
set `SRC` to this checkout's `scripts/first_read`, `MLX_SWIFT` to the local
mlx-swift checkout and `PY` to the benchmark Python interpreter. Reserve new
private output folders. Only the serial device runner should execute the
measured commands, with its idle checks and locks active.

The original research source revision is `f00d709`. The pinned
[control manifest](../low-precision/m5/builds.json) and source plans identify
the binaries and seven projection settings. The profiler uses the actual MLX
release object, the matching mlx-swift `7ede4fd6` and MLX `36969c09` headers
from local Git objects. Staging fails on changed inputs or existing destinations.
Installation packages, compiler caches and raw host logs stay private.

| Prompt IDs | Installed control | Multi-row chunk heights | Profile commands |
| --- | --- | --- | ---: |
| 8,192 | m5extended | 3 × 2,048 then 2,047 | 1,521 |
| 32,704 | m5attnl resident-fused | 15 × 2,044 then 2,043 | 5,577 |

Each prompt is fresh. The final input token is processed separately. The
earlier [packed matrix](../m5-packed/README.md), [activation fusion](../m5-unified/README.md)
and [scheduling](../scheduling/README.md) experiments provide context for
choosing an operation that removes intermediate values.

## Pair command timings with a clean first read

```sh
python3 -I -B -S "$SRC/project_gpu_stage.py" --checkout "$MLX_SWIFT"
for b in m5gpus m5gpul; do bash "build$b.sh" "$b" || exit; done
PIN=$(python3 -I -B -S "$SRC/project_gpu_run.py" "$OUT" --init)
```

Run each index in order, allowing the host to become idle between launches.
Indices 0 and 1 cover the short clean and profiled runs. Indices 2 and 3
repeat the pair on the long prompt. Save the registration hash before index 0.

```sh
"$PY" -I -B "$SRC/project_gpu_run.py" "$OUT" --pin "$PIN" --index "$I"
python3 -I -B -S "$SRC/project_gpu_verify.py" "$OUT/records" --pin "$PIN"
```

The second command replays all four trials after the last index. It verifies
the hashes, clocks, power source, sampled resident estimates, exact prompt and
prediction identities, stage order, shapes and command intervals. These
timing binaries do not export a cache digest. The candidate study below
includes separate cache audits.

The isolated Swift adapter calls asynchronous evaluation at tensor boundaries
for layers 0 through 38. The C++ Metal probe captures the first command buffer
on the actual MLX stream for each such evaluation and checks it was submitted.
It samples memory at submission and reads completed GPU timestamps, retaining
up to six buffers before waiting on the oldest. The probe raises MLX's
per-buffer limits in its own process only. Command boundaries, allocator
lifetimes, waits and peak memory can change. This probe is unsuitable for
deployment. Use the clean binary to measure first-token latency.

Each compact row contains the following values, in order.

```text
chunk layer stage m logical_output_bytes
submit_ns submitted_ns gpu_start_ns gpu_end_ns
mlx_active_bytes mlx_cached_bytes device_allocated_bytes open_including_throttle_ns
```

Stage IDs 0–9 correspond to input normalization, QKV, cache update and
position handling, historical expansion, attention, O projection, post-attention
normalization, gate/up, standalone activation and down projection. Lazy work
such as the preceding residual add can land in a normalization command.
The first chunk has no history. At 32K gate/up includes the activation.
The cache-only last layer, final input token, decode and any additional
submissions have no dedicated command rows.

Host submission and GPU timestamps have independent origins. Sum command
durations for approximate stage shares and use the interval union for
coverage. Gaps may contain work on other buffers. Neither measure establishes
GPU utilization. The host open duration includes queue throttling. Allocation
samples distinguish active, cached and device-wide allocation counters from
the process monitor's resident estimate. Logical tensor sizes can include
aliases or retained cache storage. Public counter capability and traffic-name
counts are recorded, without claiming physical memory traffic from tensor
sizes. No private performance interfaces are used.

If a final process poll has only a zero TOTAL row, strict replay fails.
Preserve the failed pair. The separate command below checks the private
monitor logs against the compact files, accounts for zero and missing polls,
and reports a rejected diagnostic. It never emits an eligible timing result.

```sh
python3 -I -B -S "$SRC/project_gpu_account.py" "$OUT" --pin "$PIN"
```

## Isolate the residual store

The candidate keeps the packed affine4 loader, GPU grid, NAX reductions and
fused gate/up activation of m5attnl. The Metal epilogue rounds the accumulated
O and down products to BF16, adds the corresponding BF16 residual, and writes
only the sum. Rounding first matters under cancellation. No hidden residual
is read for invalid tail rows. All 78 layer/role pairs must prove exactly one
call per chunk and one tail call. A strict miss aborts the trial. An unset
mode retains the original MLX path.

For each prompt the two projected tensors have a combined logical size of
`2 × 39 × (prompt IDs − 1) × 5120 × 2` bytes. Their separate store and
subsequent load would account for twice that amount at the tensor interface.
The actual residual input and final sum are still required. To estimate a
generous time limit on a fixed trace, sum the input, post, output and down
command durations. Even removing these four commands entirely could save at
most that sum if all other work stayed fixed. The real candidate retains
both matrix reductions and both normalizations. Compare the estimate with the
clean latency minus the target. Do not treat this estimate as a prediction.

```sh
python3 -I -B -S "$SRC/project_residual_stage.py"
for b in m5residual m5residualdiag; do bash "build$b.sh" "$b" || exit; done
PIN=$(python3 -I -B -S "$SRC/project_residual_run.py" "$OUT" --init --length "$N")
```

Register one fresh folder per length. The audit and timing jobs use the
same queue protocol. Run indices 0–11 for 8192 or 0–8 for 32704, then replay
the full folder with the second command.

```sh
"$PY" -I -B "$SRC/project_residual_run.py" "$OUT" --pin "$PIN" --index "$I"
python3 -I -B -S "$SRC/project_residual_run.py" "$OUT" --pin "$PIN"
```

Each study checks active cache bytes against the archived original on the
dictionary prompt. It checks the original MLX fallback using the candidate
diagnostic executable without requested modes. Timings run dictionary in
forward arm order and logbook in reverse. Every arm must reproduce the 64
predictions from the archived reference for each task, with zero reuse and
swap-outs. This proves parity on those documents only. It cannot repair an
incorrect reference answer.

| Arm | 8K | 32K |
| --- | --- | --- |
| Original | pinned MLX | pinned MLX |
| Current | m5extended | m5attnl |
| Bridge | m5attnl resident-fused | same as current |
| Candidate | m5residual | m5residual |

At 8K only the bridge-to-candidate difference isolates the new epilogue.
Compare the candidate to current separately for its practical value. The
bridge changes attention and activation paths relative to m5extended.
At 32K current already supplies the matched control. Two documents support
a screen only. Repetition requires lower waits on both against the matched
and installed paths, exact predictions, passing cache audits and a candidate
peak below 12 GiB. Keep diagnostics separate from timing.

## Offline checks

```sh
python3 -I -B -S "$SRC/project_gpu_test.py"
python3 -I -B -S "$SRC/project_residual_test.py"
```

The fixtures exercise interval overlap, stage order and dimensions, terminal
monitor races, fragment coverage, BF16 cancellation, registration, marker
counts and invalid digests. Hardware trials are required for numerical
verification of the Metal code.
