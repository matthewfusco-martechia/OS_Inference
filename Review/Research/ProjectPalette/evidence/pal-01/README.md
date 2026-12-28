# Packed register lookup lost all 192 measured pairs

The half-SIMD palette reproduced all staged coefficient words, FP32 projection accumulators, and 480 warm and measured outputs. On a 48 GiB M5 Pro under AC power the probe finished in 23.82 seconds with zero swap-outs. The primary candidate changed the loader on all three FFN projections. No branch won any of its six shape medians or 24 timed pairs at either length.

| Role | 8K longer | 32K longer |
| --- | ---: | ---: |
| Gate, up and activation | 71.33% | 62.56% |
| Down | 63.91% | 64.19% |
| Producer change, unchanged down | 48.35% | 40.28% |
| All projections, primary | 68.80% | 61.85% |

The [registered summary](verified.json) uses the ratio of chunk-weighted median sums. The primary control delivered 30.18 and 30.23 useful matrix TOP/s. The palette delivered 17.88 and 18.68. Maximum measured MLX allocation growth was unchanged within each role, including 156 MiB at 8K and 87.84 MiB at 32K for the primary. Process footprint was outside this probe.

The 75% reduction in explicit affine calculations did not pay for the new instruction and access pattern. The timings do not identify the relative cost of shuffles, registers or narrower loads. The earlier [device-tensor path](../../../ProjectDeviceMatrix/evidence/mtx-02/README.md) paid for dense temporary buffers. This loader eliminated those buffers and still lost. Keep the original packed control and stop both alternatives before document trials.

From the checkout, regenerate the summary with

```sh
D=Research/ProjectPalette
E="$D/evidence/pal-01"
python3 -I -B -S "$D/probe.py" replay "$E" \
  --pin 7c3769063a741a5bc95080cbf000bfe9a84d810c394975519adb232fce086c28 \
  --evidence 2e028abffc5af9a8377c9233e18f700bd038eebb56fdfe027474bfa3b0727fa9 | cmp - "$E/verified.json"
```
