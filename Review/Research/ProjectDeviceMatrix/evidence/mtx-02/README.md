# Full-K device tensors lost every comparison

The AC run used the 48 GiB M5 Pro, real checkpoint weights at three layers, seeded BF16 activations and the same activation output for both down inputs. The process completed in 25.60 seconds with zero swap-outs. The expansion and FP32 audit matched, as did all 480 warm-up and timed outputs. Every candidate lost all six shape medians at both lengths. Within the 192 measured pairs across four roles and 12 shapes, every candidate was slower than its matched control.

| Measured role | 8K longer | 32K longer |
| --- | ---: | ---: |
| Gate, up, activation | 74.12% | 77.67% |
| Down only | 89.42% | 77.49% |
| New gate and up with packed down, primary | 48.68% | 42.86% |
| All three projections | 70.01% | 71.89% |

The percentages use the registered chunk-weighted medians. The primary control delivered 28.26 and 28.35 useful matrix TOP/s, compared with 19.01 and 19.85 in the candidate. The primary's largest MLX allocation increments at 8K / 32K were 428 / 427.84 MiB against 156 / 87.84 MiB in the control. Both full-K branches pay for temporary dense weights. The measurements combine conversion, data movement, multiplication, epilogue and synchronization. They cannot assign causation to any one stage. No whole-request run is warranted. Keep packed NAX.

The audit also shows the previously observed generic dense down discrepancy can be avoided for these inputs. Consistency on these blocks cannot establish an identical reduction for arbitrary tensors, KV parity or a usable latency change.

From the checkout, verify all receipts and regenerate the summary with the original pinned driver.

```sh
D=Research/ProjectDeviceMatrix
E="$D/evidence/mtx-02"
python3 -I -B -S "$D/probe.py" replay "$E" \
  --pin cb353bb71cc16446d444846fbcc22bf01396a38addd9d33f749e1aa4bd3bc6a9 \
  --evidence 3230d90ba25cf77ab590958071a66903a3be5f4e4fc6349b50de8d7c69e9fcb6 | cmp - "$E/verified.json"
```
