# What would have to get faster on the M5 Pro?

**Keep the current research routes. Stop the three tested alternatives.** The 8K target still requires more than doubling the projection rate even if attention were free. At 32K doubling projections would also require roughly 3.15–3.52× faster attention. These estimates transfer the recorded AC stage shares to the earlier battery controls. No new first read is claimed here.

## Start from the right denominator

Use the same Qwen3-14B affine4 checkpoint, 4× YaRN, group-64 compressed history, BF16 live chunks and zero reused tokens. The wait runs from prepared IDs after model loading to the first greedy prediction. Original means are from the earlier stock engine. The current controls use m5extended at 8,192 and m5attnl at 32,704. A 60% reduction is relative to that block's original, so the remaining budget is 0.40 times the original wait. The current route already accounts for some of the gain.

| Timing block | IDs | Original s | Current s | 30% goal s | 60% goal s | Further cut for 60% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical battery | 8,192 | 9.046 | 8.030 | 6.332 | 3.618 | 54.94% |
| Historical battery | 32,704 | 48.849 | 43.519 | 34.194 | 19.539 | 55.10% |
| AC residual study | 8,192 | 10.134 | 9.218 | 7.094 | 4.054 | 56.03% |
| AC residual study | 32,704 | 48.937 | 43.952 | 34.256 | 19.575 | 55.46% |
| AC panel study | 32,704 | 49.264 | 43.854 | 34.485 | 19.706 | 55.07% |

Each row uses one dictionary and one logbook measurement per arm. The historical battery original ran in a separate block. For AC use the actual current route, excluding the 8K intermediate bridge and all losing variants. The profile below has only a current dictionary arm, so it cannot give an independent original-relative improvement. Do not pool these blocks. The optional AC helper uses the later counterbalanced controls.

## Reconstruct the command shares

At 8K and 32K the two AC clean dictionary controls took 8.395 and 46.975 seconds. Instrumented counterparts took 8.647 and 44.965 seconds. They reproduced all 64 IDs at each length. The GPU trace spans the first 39 full layers, with the last cache-only layer, final input and startup costs still charged to the request.

| Stage | 8K seconds | 8K share | 32K seconds | 32K share |
| --- | ---: | ---: | ---: | ---: |
| Projections | 6.992–7.092 | 80.86–82.03% | 27.036–27.614 | 60.13–61.41% |
| Causal attention | 1.122–1.123 | 12.98% | 15.718–16.066 | 34.96–35.73% |
| Both together | 8.114–8.214 | 93.84–95.00% | 42.753–43.680 | 95.08–97.14% |

The inclusive value merges the selected command intervals. The exclusive value subtracts the other commands' union from the whole union. Divide by profiled TTFT, preserving gaps and work outside coverage. Recompute the joint union directly. Dividing by summed command durations instead would count simultaneous intervals twice. Neither endpoint is a confidence interval or a utilization measurement.

Projections include Q, K, V, output, gate, up and down. At 32K gate and up already include activation, giving a generous estimate of what a pure multiply could change. The 8K activation and both history conversion commands stay fixed. Causal attention includes the online softmax. The counts include 211.03 / 842.54 trillion useful projection operations and 26.80 / 427.12 trillion attention operations. Count two operations per valid multiply-add, including the first. Padding, dequantization, normalization and softmax still cost time. They earn no additional useful operations.

For current wait C, original goal G, selected fraction f and multiplier S, modeled wait is C × (1 − f + f/S). The fixed floor is C × (1 − f). Divide C × f by G minus that floor to obtain the required multiplier. A nonpositive available budget gives no finite solution. For unequal rates, assign the projection fraction once and the remainder of the joint fraction to attention. The [report](report.json) orders the two estimates from inclusive to exclusive.

## What the model allows

Doubling projection speed alone would put the historical battery scenarios at **4.74–4.78 s** and **30.16–30.44 s**. With projections entirely free, the corresponding floors are **1.44–1.54 s** and **16.79–17.35 s**. Those zero-cost limits make the 60% target algebraically possible under the model. They say nothing about the rate at which the exact products could run.

| Timing block | IDs | Projections for 30% | Projections for 60% | Both for 30% | Both for 60% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical battery | 8,192 | 1.347–1.354× | 3.03–3.12× | 1.286–1.291× | 2.37–2.41× |
| Historical battery | 32,704 | 1.54–1.55× | 9.73–11.97× | 1.28–1.29× | 2.31–2.38× |
| AC residual study | 8,192 | 1.39–1.40× | 3.15–3.26× | 1.32–1.33× | 2.44–2.48× |
| AC residual study | 32,704 | 1.56–1.58× | 10.32–12.89× | 1.29–1.30× | 2.33–2.40× |
| AC panel study | 32,704 | 1.53–1.55× | 9.68–11.88× | 1.28–1.29× | 2.31–2.38× |

The earlier [planning calculation](../../docs/prefill/project-profile/backend-decision.md) instead held the historical battery goal fixed against each clean AC dictionary wait. The same calculation here produces 3.264–3.375× and 20.422–34.937× projection speedups for 60%, or 2.493–2.540× and 2.508–2.592× together. At 32K only 0.81–1.41 seconds remain for projections on that mixed basis. Small changes to the reference or attributed overlap have a large effect on that denominator. Report the paired controls as the comparison and this mixed calculation only as sensitivity.

## Decide what earns another test

* [Full-K device tensors](../ProjectDeviceMatrix/evidence/mtx-02/README.md) preserved all checked words and increased primary block times by 48.68% and 42.86%.
* [Register lookup](../ProjectPalette/evidence/pal-01/README.md) cut explicit affine evaluations by 75%, yet increased full block times by 68.80% and 61.85%. Both matrix studies lost all 192 pairs apiece across the four roles.
* [Dual-stream eligibility](../ProjectDualStream/evidence/dual-01/README.md) saved 0.67% in short paired dispatches and cost 0.67% at 32K. The projected whole-read effects were +0.28% and −0.29% saved. Physical overlap was unmeasured.

The [repeated-panel arithmetic proxy](../../docs/prefill/project-cycle/evidence/square-01/verified.json) reached 32.22 useful TOP/s. Charging even that rate to all projection work predicts 7.99–8.09 s and 42.94–43.50 s on the historical battery scenarios. If that same rate held for every projection and attention operation, reaching 60% would still require removing 56–58% and 54–56% of combined useful arithmetic at zero extra cost. This is a sensitivity case. No counter measured silicon peak or independent DRAM traffic.

**No further queue request is justified by these results.** The one reason to reopen would be a genuinely different execution backend that natively consumes packed group-64 codes, scale and additive bias while preserving the BF16 round before ordered FP32 accumulation. Such support has not been established. A scale-only block multiply cannot move the bias correction past the per-weight BF16 rounding step. Reject unsupported semantics before measuring.

If that prerequisite changes, test the full real-weight projection mix once, including packing, conversion, epilogues, tails and completion. Compare every FP32 and BF16 word against packed NAX. Stop at the first mismatch or if the weighted cost over the registered full and tail widths fails the exclusive 30% rate requirement at either length. The historical battery estimate is 44.01 / 50.03 useful TOP/s for projections, or 40.74 / 39.61 for a replacement covering both stages. Recompute these thresholds from a fresh same-power original and control before a new trial. The older mixed-power screening values were 44.66 / 54.49 for projections. A passed operator screen would still require unchanged greedy IDs, active KV, fallback and answers on fresh paired documents in reverse orders, a sampled peak under 12 GiB and zero swap-outs.

## Offline reproduction

```sh
D=Research/ProjectAmdahl
python3 -I -B -S "$D/test_budget.py"
python3 -I -B -S "$D/budget.py" | cmp - "$D/report.json"
python3 -I -B -S "$D/budget.py" --ac "$CONTROL_REPLAY"
```

The first two commands require only the standard library and 13 public inputs listed in [budget.py](budget.py). They recheck both trace unions, geometry, operation counts and the frozen result summaries. Follow the three study links to replay raw timings separately.

The optional third command takes the completed AC controls.py replay JSON for the registered ac-02 block. Python callers can pass the replay dictionary to `fresh(summary)`. The helper checks the plan identity, four audits, both repeats, timing means, wins, sampled limits, target arithmetic and frozen field scores. The coordinator's verifier must validate the original records first. The returned multipliers and rates are in `lengths[size].estimates[goal][group]` with goal `30` or `60` and group `projections` or `combined`. Fresh waits are observed. The stage shares still come from the older AC traces, and the corresponding acceleration estimates are conditional.
