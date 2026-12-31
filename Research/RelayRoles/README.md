# Seven projection roles at 2,048 rows

**Hold device use until the separate [order witness](../RelayOrder/README.md) passes under supervision.** This is a synthetic arithmetic check of the existing [RelayWitness](../RelayWitness/README.md) library. No engine, stock reader, fallback, device queue or model changes. The hypothesis is that direct tensors and the smaller shared bank preserve the registered projection helper's K16 order throughout a real reduction length.

## What the host compares

Use the [Qwen3-14B shapes and dependencies](../../Review/scripts/first_read/M5Unified.swift) once, in Q, K, V, O, gate, up, down order. M is fixed at 2048. X is deterministic BF16 with shared QKV and shared gate/up inputs. O receives a synthetic context. The activated product feeds down. The fixture uses affine4 G64 with varying BF16 scale, bias and codes. No document, cache, reserved evaluation, original weights, normalization or attention computation enters the host.

| Role | N | K | First columns of the three 32-column stripes |
|---|---:|---:|---|
| Query | 5120 | 5120 | 0, 1216, 5088 |
| Key | 1024 | 5120 | 0, 480, 992 |
| Value | 1024 | 5120 | 0, 704, 992 |
| Output | 5120 | 5120 | 0, 4768, 5088 |
| Gate | 17408 | 5120 | 0, 5952, 17376 |
| Up | 17408 | 5120 | 0, 7136, 17376 |
| Down | 5120 | 17408 | 0, 3264, 5088 |

1. CPU-expand each weight to BF16. The [original helper registration](../../Review/scripts/first_read/project_hot_stage.py) requires the packed and attention fragments to share SHA-256 6da6be0cc180cfb1faffa5d31147e73d31485e0c5d5bc6c83e0892bcb4b7d8b2. The generator checks that fragment from the pinned public attention source, retaining the [parity lane map](../../Review/Research/ProjectMatrixParity/capture.metal). Rebind contiguous panel reads to the same words in full row-major matrices. One 32-lane group owns 16×32 outputs. Verify each final reference conversion against CPU nearest-even and reject nonfinite data. This controls the arithmetic primitive only. Separate expansion, loads, instrumentation, grid, Metal build flags and handoffs differ from the MLX reader.
2. Narrow runs use all rows and all K for **96 columns per role**. Check 4,620,288 decoded BF16 coefficients and 591,396,864 signed FP32 carry words, every K16, with zero tolerance. Compare the last carry to the narrow final and that final to the matching slice of the full control. Coefficient witnesses come from the first row group. Neither intermediate values outside the sampled columns nor unobserved compact registers are certified.
3. Check all 106,954,752 output coordinates in two separate full-width launches per role. The audited panel must match reference FP32 and BF16. Compact must match BF16 and leave the poisoned FP32 plane untouched. Stop at first failed command, guard, input-plane digest, missing write, conversion or byte mismatch. Stderr identifies role and phase.
4. Run the same isolated activation on each verified gate/up pair. Compare the 35,651,584 BF16 SiLU words and as many activated products. Independently round the final product on CPU. This checks the projection-to-activation boundary. It cannot independently certify MLX sigmoid semantics. The expression comes from [the fused helper](../../Review/scripts/first_read/m5_unified_fusion_source.py). The standalone compiler initially rejected ambiguous BF16 abs and then an implicit sigmoid narrowing. Explicit float widening before abs and BF16 conversion after sigmoid compiled. This separate dispatch differs from stock short compiled SiLU and long fused gate/up.

There are 65 serial commands. A role completes before its buffers are released. Reuse two prefix planes across its three stripes. The largest pair is 570,425,344 bytes for down. Count every guarded buffer including 256 bytes on each side. The peak requested live buffer sum is 1,140,466,688 bytes. Refuse requests above 2 GiB and reject any final count discrepancy. The process footprint additionally includes allocator, driver, library, retained pages and supervisor costs. Only supervised sampling measures it.

## Offline reproduction

Use an empty private scratch directory OUT and set BIN to the mounted Metal compiler directory. Never commit generated helper sources or binaries.

~~~sh
set -e
export TMPDIR="$OUT" CLANG_MODULE_CACHE_PATH="$OUT/modules"
mkdir -p "$OUT/modules"
python3 -I -B -S test_roles.py -v
xcrun clang++ -std=c++20 -Wall -Wextra test_fixture.cpp -o "$OUT/test_fixture"
"$OUT/test_fixture"
python3 -I -B -S control.py > "$OUT/control.metal"
"$BIN/metal" -std=metal4.0 -fno-fast-math -fmodules-cache-path="$OUT/modules" -c "$OUT/control.metal" -o "$OUT/control.air"
"$BIN/metallib" "$OUT/control.air" -o "$OUT/control.metallib"
xcrun clang++ -O2 -std=c++20 -fobjc-arc -Wall -Wextra -Werror -framework Foundation -framework Metal roles.mm -o "$OUT/roles"
~~~

The C++ CPU fixture checks packed nibbles, rounding, signed zeros, changed casts and poison rejection. Its intentional zero mismatch prints a diagnostic. Four Python checks independently cover lane ownership, aligned stripes and bounds, pinned source and protocol. Both offline suites and both builds passed. No device run or numerical result here.

## Supervisor contract

Pin host, original witness library and control library separately. Arguments after the executable are the candidate metallib, control metallib and mandatory --barrier. The host emits one R byte before any Metal use. Sample startup before G. Continue sampling through the single JSON line, sample again, send E and require a timely zero exit and clean containment. Compare the result exactly with the final dictionary from test_roles.py. Use the existing exclusive lock, order prerequisite, load and swap checks, AC power, strict process and reserve guards, cancellation and 60-second deadline. A partial capture cannot qualify. Any launch spends its registration.

Only after exact parity consider paired mixed service at 2048 rows with attention, both orders, including extra traffic, activation, fences and drain. Hold all other widths until both orders show a net gain. This host supplies no timing, quality or admission credit.
