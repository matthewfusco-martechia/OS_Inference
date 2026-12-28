# M5 Pro resident attention with one block of lookahead

This is a synthetic operator screen. The control is the unchanged 32K
`m5attnl` resident adapter and Metal source. Both paths invoke the same
`M5AttentionNext.convert("resident", ...)` for historical affine4 K/V and
live BF16 K/V. The separate candidate pipeline retains the 64-query,
32-key, 128-channel geometry and 4 SIMD groups. It primes a score tile,
issues the next tile's first four QK updates among the current softmax
operations and issues the other four among the four PV column pairs.
The final complete tile drains before the unchanged causal edge loop.
Each score's eight QK products and each output's two PV products per
block keep their original order. The running max, sum, rescaling and
barriers stay in place.

The experiment asks whether independent QK work can hide some dependency
latency in online softmax and PV. Source order cannot guarantee overlap.
The second score tile adds 16 FP32 values per lane and may increase spills
or reduce occupancy. A speedup on these shapes would justify a separate
first-read test. The probe has no model, user input, cache reuse, public
API, or app integration.

## Preregistration

| Item | Frozen choice |
| --- | --- |
| Platform | Apple M5 Pro, 48 GiB, AC power, serial hardware lock |
| Control input | Two Swift sources from `sourcem5attnl` with hashes in [sources.py](sources.py) |
| Control and candidate identity | `c7d9d24a38c8308551e7371ef5cf9c4c094c2f109989f065e3983ce045b01bf9` |
| Stage manifest SHA-256 | `3b54200c77c0da8ba1a3901a1f11b1a616189a1d5b71f3c67ec4e00feda70bdf` |
| Inputs | Same seeded BF16 tensors, affine4 group 64, capacities, strides and causal MLX oracle as [M5AttentionNextBench.swift](../../scripts/first_read/M5AttentionNextBench.swift) |
| Geometry | Three nonempty histories at 8,192 and fifteen at 32,704. Width 2,048 or 2,044, with one row held out on the last chunk |
| Samples | One checked warmup per method per shape, then eight pairs AB BA BA AB BA AB AB BA. A is resident and B is lookahead |
| Correctness | Every dense K/V word and all warm and timed outputs must match finite BF16 references bitwise. Both adapters must reject unsupported inputs. The long selector must decline all three short shapes and a one-row start shift |
| Screen | Advance only if all checks pass and the 15 long-shape candidate medians sum to at most 90% of the corresponding resident sum |
| Integrity | No new swap-outs, AC at both ends, elapsed and wall clocks within 500 ms, one complete run within 360 seconds |

The generated host checks the short selector decline and executes the
synthetic MLX fallback, verifying it separately against the oracle. It
also calls the raw candidate on all three short shapes for coverage.
Short timings have zero weight in the decision. No installed 8K engine
runs in this study. Each timing includes conversion, attention, host
dispatch, evaluation and completion on the MLX stream. The timer excludes
input generation, compilation, warmups and output checks. Memory fields
measure MLX allocation growth. Process footprint and per-kernel GPU
timestamps require separate trials.

## Build and run

Set `LA` to the absolute path of this folder and `OUT` to a fresh private
evidence directory outside the package. Run from the original private
`pbench` folder with the pinned objects, headers and adjacent release
bundles. The lock owner supplies `OS_CORE_QUEUE=1` and `OS_LOCAL_M5_QUEUE=1`
to the build and run. The scripts do not acquire another lock. Use
`set -e` to stop on failures.

```sh
set -e
python3 -I -B -S "$LA/test_lookahead.py" --parent sourcem5attnl
python3 -I -B -S "$LA/lookahead.py" stage .
bash lookaheadprobe/build.sh
PIN=$(python3 -I -B -S "$LA/lookahead.py" register . "$OUT")
printf '%s\n' "$PIN"
python3 -I -B -S "$LA/lookahead.py" run . "$OUT" --pin "$PIN"
```

The stage creates only `lookaheadprobe/`. A new registration creates
`$OUT/records/plan.json` with the source and program hashes, object
hashes, full schedule and fixed gate. Record its printed SHA-256 before
launch. The runner checks these inputs before and after executing a
single `lookaheadprobe/bench full` and creates `samples.jsonl` and
`clock.json`. It refuses to overwrite previous evidence. Keep incomplete
runs separate. The registration binds the local binary to the trial. It
cannot independently prove the provenance of a local build.

## CPU replay

Retain the three records files, the registration pin and the report's
`evidence_sha256`. The following works from any directory without a
build, private checkout, MLX installation or device.

```sh
python3 -I -B -S "$LA/lookahead.py" replay "$OUT" --pin "$PIN" --evidence "$EVIDENCE"
```

The equivalent Python entry point is
`runpy.run_path(str(LA / "lookahead.py"))["replay"](out, pin, evidence)`.
Omit `evidence` only when obtaining the first evidence digest.
`lengths["32704"]["vs_resident"]["lookahead"]["saved_pct"]` reports the
ratio of summed medians, alongside shape and paired wins. Use
`advance_to_first_reads` for the decision. An exact timing loss remains
a valid negative result. A numerical mismatch exits with a failure.

A follow-up would require a fresh registration on the same device and
power, original and installed controls, reversed document order, exact
64 predictions and active cache, fallback parity, zero swap-outs, peak
below 12 GiB and at least 3% lower clean latency on each document. No
such candidate engine is generated here.
