# Two streams missed both first-read thresholds

The 48 GiB M5 Pro ran on AC power with zero swap-outs. The [replay](verified.json) matched 979,685,376 dense K/V words and 11,306,373,120 BF16 output words including warm-ups. Both arms had the same maximum MLX allocation increment per length. This is a synchronized host timing of two operations, with the correct attention boundary but synthetic inputs, excluding cache append and layer reordering.

| Observed quantity | 8,192 | 32,704 |
| --- | ---: | ---: |
| Pair times won | 29 / 48 | 92 / 192 |
| Case medians won | 6 / 6 | 10 / 24 |
| Single / dual sum of medians, ms | 271.52 / 269.71 | 1,581.12 / 1,591.69 |
| Observed saving | 0.667% | −0.669% |
| Predeclared minimum saving | 7.238% | 6.959% |
| Order-specific savings | −0.040%, 0.327% | −1.334%, −0.391% |
| Modeled wait reduction | 0.277% | −0.288% |

The short case won each pooled median, but one timing order regressed and the magnitude fell well short of the 3% whole-wait proxy. The long case lost each layer sum. Distinct streams made work eligible to overlap. Physical overlap was unmeasured. Stop this schedule before document tests.

From the checkout, regenerate the frozen summary with

```sh
D=Research/ProjectDualStream
E="$D/evidence/dual-01"
python3 -I -B -S "$D/probe.py" replay "$E" \
  --pin 1d7422b37a091896d924154bdc305fe69fe888dd670390f76611d8d1bf68b5b1 \
  --evidence dc661ed0b38f4258656168f63fb1c946dd1401ec8c49157e2874d8fccf99806c | cmp - "$E/verified.json"
```
