# Register lookup for packed affine4

The [full-K comparison](../ProjectDeviceMatrix/evidence/mtx-02/README.md) preserved every checked word but lost 192 of 192 measured pairs. The primary path increased the largest per-call MLX growth by 272 MiB at 8K and 340 MiB at 32K. This test keeps four-bit weights and the installed packed NAX path throughout the timed graph. It adds no expanded device matrix, per-request conversion pass or extra barrier.

## Mechanism

A group contains 64 codes and just 16 possible dequantized BF16 levels. Two halves of one SIMD group each serve a different weight row. Within each half, lane `j` computes level `j` in FP32 and rounds once to BF16. Each lane then selects four values with register shuffles using the low-to-high nibble indices from a 16-bit packet. Eight rounds supply 16 channels per SIMD group. The loader publishes 64 × 64 active words using the original 72-word row pitch. Its fetch runs at the same prefetch point. The four K16 steps, NAX FP32 accumulators, tail bounds, barriers, projection grid and activation arithmetic stay fixed.

For finite normal scales away from underflow, the control's high-nibble expression `(q × 16) × (scale / 16)` and `q × scale` have identical FP32 products. Scaling by a power of two is exact in that range. The probe independently checks every coefficient of all nine real-weight matrices, as well as individual FP32 gate, up and down results and completed BF16 outputs. The fused audit writes both accumulators before their casts. No equivalence is assumed for arbitrary subnormal inputs. Factoring an affine scale outside the matrix reduction would cross a BF16 rounding boundary, so it is excluded.

Per full block the source describes 8,556,380,160 conversions across 32 row tiles for the control. The candidate needs 2,139,095,040 affine evaluations, the same number of metadata shuffles, and 8,556,380,160 lookup shuffles. Each lane reads eight 16-bit packets instead of four 32-bit words. The total number of requested code bytes stays the same, though memory transactions can change. Register pressure, divergent shuffle indices and the larger number of load instructions may erase any savings. With free replacement overhead the exposed affine step would need to account for at least 5.98% / 8.24% of control block time to clear the screen at 8K / 32K. The available command traces cannot resolve that fraction.

## Reproduce

Run the offline tests from the checkout. An optional `--parent` path to pbench also verifies the generated Metal header and the exact NAX source body in memory.

```sh
AP="$PWD/Research/ProjectPalette"
python3 -I -B -S "$AP/test_probe.py"
```

Only the M5 queue owner may build and run. Inside the exclusive lock on AC with `OS_CORE_QUEUE=1` and `OS_LOCAL_M5_QUEUE=1` exported, change to the frozen pbench and choose a fresh OUT. The stage must print `1f39f993082af9b21b53233b40dffe13ed82645fd45b05d60c9b7b99d9588de9`. Keep the registration pin before running.

```sh
python3 -I -B -S "$AP/probe.py" stage .
bash paletteprobe/build.sh
PIN=$(python3 -I -B -S "$AP/probe.py" register . "$OUT")
echo "$PIN"
OSCILLA_MODEL_DIR=../qwen/profile python3 -I -B -S "$AP/probe.py" run . "$OUT" --pin "$PIN"
python3 -I -B -S "$AP/probe.py" replay "$OUT" --pin "$PIN"
```

Replay accepts `--evidence SHA256` for the receipt of all three records. It uses this folder, the [original driver and its four pinned dependencies](../ProjectDeviceMatrix/README.md), plus `Research/ProjectDeviceMatrix/evidence/mtx-02/records/samples.jsonl`. The study binds the original queue, source, input, clock and anti-tampering checks to its own stage and summary. All four MLX hashes per shape must equal the previous run, including the activation and final down output. The original driver and stage remain unchanged.

## Decision

The primary arm `all` changes only the packed loader in gate, up and down. Arm `block` changes gate and up only. Producer and down calls are measured independently as well. Use layers 0, 19 and 38 at 2048, 2047, 2044 and 2043 rows. Each role gets one warm pair and AB BA BA AB measured pairs. The check covers both results of every pair. Times include graph creation, weight access, staged decoding, projection and GPU completion. The large coefficient audit runs separately in both studies. Peak MLX increments exclude non-MLX memory and cannot establish the process footprint.

Advance only when all 12 cases are exact, both lengths meet the original 3% exclusive wait proxy and each wins at least four of six shape medians, including at least two full-width wins. Weight full/tail medians 3:1 and 15:1. This requires about 4.48% and 6.18% shorter full blocks. Exploratory arms cannot substitute. These estimates use earlier AC profiles. The screen cannot qualify release, predict text quality or establish a whole-request speed gain. Even free FFN would miss the historical 32K 60% goal under the same fixed-remainder model.
