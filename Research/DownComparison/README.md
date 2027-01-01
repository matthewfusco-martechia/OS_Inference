# Down projection timing on the M5 Pro

**Reject the 32-thread cooperative kernel for this shape.** It matched every checked output but took 80.49% longer than the staged kernel. Keep the current engine and MLX fallback. No model or first-token measurement was made.

The [previous mixed trial](../ConfirmedCost/README.md) changed the schedule and matrix geometry together. Its largest additional delay was in the down projection. This comparison isolated that operation. The [cooperative version](../CooperativeDown/README.md) halves the logical scale and bias loads per tile by sharing them within a SIMD group. Its selected intermediate checkpoints passed before timing. We tested whether this could reduce elapsed time for the full projection.

## One physical comparison

One M5 Pro with 48 GiB on AC used a single serial Metal queue. Both kernels consumed the same corrected BF16 activation and affine 4-bit weights at M = 2,048, N = 5,120, K = 17,408. A used 128 threads and 18,432 static threadgroup bytes. B used 32 threads and zero static threadgroup bytes. Both used an 80 × 32 grid. One warmup pair preceded four measured pairs. Each invocation had a fresh output buffer fill. The observation includes all ten dispatches.

| Run order | Staged A (ms) | Cooperative B (ms) | B minus A (ms) |
| --- | ---: | ---: | ---: |
| AB warmup | 21.522791 | 39.015625 | +17.492834 |
| AB | 21.639292 | 38.915000 | +17.275708 |
| BA | 21.601292 | 38.690667 | +17.089375 |
| AB | 21.511833 | 39.083000 | +17.571167 |
| BA | 21.459167 | 38.916666 | +17.457499 |
| Measured mean | 21.552896 | 38.901333 | +17.348437 |

B was 80.76% slower in AB and 80.23% slower in BA. Adding each pipeline's setup once per order left B behind by 34.851001 ms and 34.551000 ms across the two pairs in each order. The pooled median increased 17.3592705 ms. Including the warmup and each setup once across the whole experiment cost B an additional 86.890709 ms.

| Mean per measured invocation (ms) | Staged A | Cooperative B |
| --- | ---: | ---: |
| Prepare command | 0.019500 | 0.018011 |
| Encode and issue | 0.021573 | 0.019688 |
| Wait and check completion | 21.504083 | 38.856292 |
| Read clocks and allocations, drain | 0.007740 | 0.007344 |
| GPU interval within the above wall time | 20.748063 | 38.098812 |

The GPU interval increased 83.63%. The combined host costs outside the wait decreased by only 0.003771 ms per invocation. A faster command submission path would leave almost the entire measured gap. These intervals cannot tell us the contribution of register pressure, spills, occupancy or memory traffic.

Pipeline creation took 0.060958 ms for A then 0.065084 ms for B. A was used for gate and up during fixture preparation, so this observation cannot compare cold starts. Within the 3,736.083459 ms host interval, initial common setup took 26.962917 ms, the fixture and dense reference took 1,136.655166 ms, output audits took 2,264.950750 ms, output fills and gaps took 5.031126 ms, and the final interval took 0.002125 ms. Fixture and audit work was outside the paired clocks. Teardown occurred after this interval.

## Checks and limitations

The five libraries were pinned separately from the host build. Six preliminary dispatches generated gate, up, the [corrected product](../CorrectedDown/README.md), two independent activation checks and the dense down reference. A separate CPU pass regenerated the input, codes, scales, biases and expanded weight hashes. The host checked full SiLU and product equality, finite values and FP32 to BF16 conversion. Each of ten results matched all 10,485,760 reference BF16 positions, for 104,857,600 comparisons. These are repeated synthetic positions. The dense result was computed during the run. The ordinary kernel's internal accumulators were unobserved here.

One guarded arena held 761,077,504 bytes. The maximum sampled Metal allocation was 762,019,840 bytes for each arm. Ten process samples peaked at 853,689,424 bytes for the combined experiment. Both pipelines and reference buffers coexisted. A per-arm process peak, actual bandwidth and transient maxima remain unknown. CPU idle ranged from 88% to 99% across four admission pairs, GPU readings were zero and neither swap counter changed. The benchmark, reap, supervisor, wrapper and independent verifier all returned zero.

The screen required lower wall and GPU totals in each order, lower totals after including setup, a lower pooled median, a lower total including warmup and setup, and no higher observed allocation. All four measured pairs lost. **Stop here.** No tail shapes, mixed workloads, service promotion or latency credit follow from this result. The [incumbent profile](../QueryTile/README.md) identifies gate/up as the larger short-context target and causal attention as the larger long-context target. A new design needs a whole-request cost case before another launch.

## Reproduce the offline checks

Run in this directory with Python 3.

```sh
python3 -I -B -S -m unittest discover -s .
python3 -I -B -S audit.py --operands
```

[observed.json](observed.json) retains relative durations, integer ratios for GPU intervals, sample sizes and synthetic digests. [audit.py](audit.py) checks the published evidence, rebuilds paired decisions from the individual intervals and can regenerate all five input hashes. [source.py](source.py) reconstructs the exact observation host in memory. [review.py](review.py) validates the original binary layout and keeps both arms ineligible for deployment. The tests use synthetic records to exercise the parser. No launcher, device identifiers, absolute clocks, binary capture or model data are included.
