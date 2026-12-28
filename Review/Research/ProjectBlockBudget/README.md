# Should one Metal group stream the entire feed-forward block?

**No device trial for this design.** To avoid storing the activation, let one group consume successive 64-channel slices immediately, in the original reduction order. The owner would need 1.25 MiB of live FP32 accumulators for 64 complete output rows. Saving and reloading all of them at the 271 boundaries adds about 21.17 GiB of logical device traffic per aligned block. Removing the activation path saves at most 5.65 GiB under the same source accounting. Even the favorable arithmetic scenario below misses both first-read milestones.

## Replay

Use Python 3.10 or later with the standard library. From the review root run

```sh
D=Research/ProjectBlockBudget
python3 -I -B -S "$D/test_budget.py" --repo .
python3 -I -B -S "$D/budget.py" --repo . | cmp - "$D/report.json"
```

The [23 inputs](inputs.json) are pinned. No model, private build, Git checkout, device or tokenizer is required. The [report](report.json) splits observations, source counts and scenarios. The replay cross-checks the paired binary settings, 64 predictions, every chunk and layer position, FFN output sizes and the recorded timing totals. Existing trace verifiers remain responsible for the full trial protocol.

## Observed time

One fresh AC dictionary pair per length used 39 complete layers and all prompt rows except the last. The 8K path uses separate gate and up projections in one recorded command, followed by activation and down. The 32K path fuses gate, up and activation, then projects down. Both use the same packed down kernel. The last layer, last token, attention and other work remain in TTFT. All durations below are seconds.

| Metric | 8,192 | 32,704 |
| --- | ---: | ---: |
| Clean / profiled TTFT | 8.395 / 8.647 | 46.975 / 44.965 |
| Gate and up / separate activation / down | 3.825 / 0.131 / 1.909 | 14.941 / fused / 7.431 |
| FFN command union / excluding overlap with other commands | 5.865 / 5.787 | 22.373 / 21.823 |
| GPU block span union, including internal gaps | 5.867 | 22.373 |
| Host submission union / block span union | 0.021 / 0.268 | 0.056 / 0.592 |
| Host time opening FFN commands, including queue throttle | 0.873 | 3.397 |

Each span runs from the first recorded start to the last end **within one chunk and layer**, then overlaps are merged. Exclusive time is the union of all commands minus the union of all other stages. Host spans run from first submit to last submitted, including internal waits. The host and GPU clocks have independent origins. They cannot be merged or added. Opening a command can wait for the oldest of six pending commands from a different stage. It gives no direct measure of dispensable CPU work. The device reported no traffic counter names or dispatch sampling. A command can include multiple dispatches and dependencies. Unpack, accumulation and fused activation durations cannot be separated from these traces.

## Packed block accounting

The original build plans pin the 8K `m5extended` and 32K `m5attnl` binaries and wrapper identities. Replay regenerates the extended wrapper from `M5Packed.swift` and `m5_more.py`. The staged packed and fused headers were inspected by hash. Offline replay checks their registered identities and the public source generators. It does not reconstruct the upstream MLX headers or inspect compiled instructions.

For each of 156 or 624 blocks, the input has 5,120 BF16 columns and the intermediate has 17,408. Real row counts are 2,048/2,047 or 2,044/2,043. Clamping fills the last tile to 2,048 for matrix work, and stores include only valid rows.

* The three weight matrices have 267,386,880 coefficients. Their distinct group-64 affine4 codes, scales and biases occupy 143.4375 MiB per layer. Thirty-two row tiles decode each coefficient again, giving 8,556,380,160 BF16 conversions per block. Each 128-thread group decodes one 64×64 tile per K step. Every lane fetches four packed words, one scale and one bias. Two lanes address the same metadata. A multiply and an addition count as two operations for both affine conversion and matrix accounting. The report keeps these separate.
* Each decoded BF16 right-hand tile is written once to threadgroup storage and read by four SIMD groups. Two padded buffers occupy 18 KiB per group. Across a block the source describes 15.9375 GiB of scratch writes and 63.75 GiB of reads. The ordered matrix work is 66,846,720 logical 16×32×16 calls. Instruction issue and memory transactions can differ.
* Both producer routes load the input across 544 output panels. Down loads the activation across 80 panels. The logical device loads are 10.625 and 5.3125 GiB per block. The source's unused final activation prefetch is reported separately. A compiler may remove it.
* The 8K control writes two gate/up tensors, reads them for SwiGLU, writes one activation and finally writes down. The 32K control elides the first two tensors but retains the exact casts inside its fused epilogue. No standalone layout copy is charged. Full-request FFN tensor writes are 34.12 and 53.52 GiB respectively. Tensor edges, lane loads and scratch transfers describe different views of overlapping work. None measures DRAM bandwidth.

## Stop rule and forecast

The proposed owner computes two paired 32-channel producer panels per slice and immediately updates every down column. It keeps the same BF16 casts and FP32 K16 order. With one owner per 64 rows, 32 groups cover a chunk. Each must hold 64 × 5,120 FP32 values across 272 slices. A full spill costs two transfers of four bytes per active element per boundary. Even crediting every removed source activation load, the owner must retain 73.3% or 74.5% of partial state merely to break even on logical device volume. Two independent output owners recomputing both producers raise matrix work to 5/3 of the original. This closes the full-spill design. A proposal to reopen it needs a demonstrated retention or sharing mechanism and measured whole-block performance.

| Conditional planning result | 8,192 | 32,704 |
| --- | ---: | ---: |
| Measured useful matrix TOP/s over FFN command union | 29.13 | 30.49 |
| Conservative fusion credit across clean prompt | 0.93% | 0.00% |
| Optimistic fully hidden overhead credit | 6.36% | 2.47% |
| Clean TTFT with all FFN time removed | 2.701 s | 23.602 s |
| FFN rate required for 30% milestone | 45.68 TOP/s | 67.41 TOP/s |
| FFN rate required for 60% milestone | 180.78 TOP/s | No finite rate |

The conservative case applies only the weighted fused versus separate ratio from the complete packed synthetic block in `frag-02` to exclusive FFN time. Its synchronized wall measurements include unpacking from already quantized weights. The long control is already fused. The optimistic case gives all overlap to the FFN, hides all additional costs and prices padded arithmetic at the `square-01` medians of 32.55 and 31.37 TOP/s for the two reduction lengths. The older `hot-01` helper medians imply regressions under exclusive accounting. Both helpers recycle small BF16 operands. They establish no hardware ceiling or guaranteed savings. The forecast excludes any spill penalty.

For measured profile time P, clean time C, chosen interval I and replacement R, the modeled TTFT is `C × (1 − (I − R)/P)`. Setting R to zero and taking the entire union gives the conditional floor. The 30% and 60% milestones are 70% and 40% of the earlier original means on different power and workloads. Required rates refer to padded matrix work on the profile clock. Each length has a single trace and the observed clean/profile differences are substantial. Real changes still require exact outputs, active KV and matched first reads in both orders.
