# Can adjacent chunks hide the nonmatrix work?

**Decision. Stop before a device job.** In the installed M5 Pro G64 command traces, hiding *all* normalization, position/cache work, expansion and standalone activation while leaving the matrix timeline intact saves at most 3.65% at 8K and 2.47% at 32K. A two-lane schedule that retains each operation and joins adjacent chunks at every layer misses a 3% whole-wait planning hurdle at 32K even with perfect foreknowledge. A single trace-informed issue order misses at both lengths. No timing or deployment credit follows from this calculation.

## Reproduce offline

Run from the checkout root with stock Python 3.

```sh
python3 -I -B -S Research/ProjectOverlapCeiling/ceiling.py
python3 -I -B -S Research/ProjectOverlapCeiling/test_ceiling.py
```

The tests reproduce [report.json](report.json) byte for byte apart from trailing whitespace, enumerate small schedules independently, and reject changed records, crossed cache lifetimes, lane conflicts, missing tails and wrong output shapes. The pinned [interval reader](../ProjectSpeedFrontier/frontier.py) authenticates the two [8K](../../docs/prefill/project-cycle/evidence/tail-8192) and [32K](../../docs/prefill/project-cycle/evidence/tail-32704) dictionary command records and their verified summaries, [AC-02](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) and [dual-01](../../docs/prefill/project-cycle2/evidence/dual-01/verified.json). Those six JSON inputs and that reader are the only external replay dependencies.

## What could overlap

The [dual-stream probe](../ProjectDualStream/README.md) sought concurrency between **two large tensor workloads** after their inputs were ready. It measured +0.667% and −0.669% isolated savings. The [layer-major reader](../../docs/prefill/stream/README.md) shared history expansion and later combined projection launches. Here the two chunks retain **separate** BF16 live data, original historical conversions and unchanged K reduction and attention order. One serial lane owns QKV, attention, O, gate/up and down (commands 1, 4, 5, 7, 9). A second owns every other command. The lanes represent possible concurrent scheduling on one GPU. Neither exclusive execution resources nor extra bandwidth are assumed available in hardware.

The [stage recorder](../../scripts/first_read/project_gpu.swift#L10), [cache timing hooks](../../scripts/first_read/project_gpu_stage.py#L65) and [FFN hook](../../scripts/first_read/balance_profile.py#L194) define the boundaries. There are 39 full layers. Chunk width is 2,048 or 2,044, the last chunk loses one row and the final token stays separate. Expansion 3 is absent on chunk zero. At 32K, 7 includes the activation, so no separate 8 exists. Stage 0 can contain a pending add. Command timestamps cover whole buffers, including waits, with no dispatch or DRAM counters.

* Visit adjacent chunks A and B layer by layer. Both inputs must be ready. Within each chunk preserve the command chain. Finish A attention before B writes the same layer cache. Preserve the exact append offset, the live-row boundary, mask and physical pitch. The [resident converter](../../scripts/first_read/M5AttentionNext.swift#L112) illustrates the required past-versus-live split. Earlier attention must never read B's state.
* Join both before the next layer. Keep layer 39, final prompt row and generation on their original path. The [older layer-major adapter](../../scripts/first_read/m5_stream_stage.py#L221) shows the offset, completion and cancellation checks a real implementation needs. This schedule would also need event ownership and a final drain before publishing cache state. Use stock before any mutation if unsupported. Discard a partially updated transaction on failure.
* For each of 78 or 312 layer pairs, enumerate both serial-lane orders by merging the two chains. Issue each command at its earliest legal time. At equal progress keep nondominated finish times for both chains, both lanes and A attention. Any discarded state has a survivor able to issue the same suffix no later. This gives an optimistic per-pair optimum with time known in advance. Independently validate one witness per pair. The separate fixed order in `fixed()` takes its cue from common optimal paths on these same traces and needs no runtime oracle.

## Measured intervals and conditional savings

| Quantity | 8,192 | 32,704 |
|---|---:|---:|
| Instrumented dictionary first wait | 8.6467 s | 44.9649 s |
| Companion clean dictionary wait | 8.3951 s | 46.9754 s |
| Recorded command union | 8.5296 s | 44.7928 s |
| Existing overlap charged back | 102.3 ms | 1,018.6 ms |
| Auxiliary duration sum | 416.8 ms | 2,040.7 ms |
| Time exclusively auxiliary | 315.2 ms | 1,112.5 ms |
| Additional concurrency in best legal pair schedule, net | 263.4 ms | 473.6 ms |
| Best legal fractional saving | 3.047% | 1.053% |
| Fixed order saving | 2.500% | 0.301% |
| Best order with 1% longer occupied schedule | 2.091% | 0.068% |

Let U be the GPU interval union, S the sum of original command durations and P the sum of paired makespans. **Net saving = (S − P) − (S − U) = U − P.** The denominator is the corresponding instrumented first wait. Existing matrix overlap is also lost on serialization. All uncovered time stays charged. Host clocks, singleton work and isolated dual-stream timings yield no extra credit. This conditional ceiling assumes original command durations, no extra synchronization costs and full coexistence of unlike commands. Real reissue could alter the durations in either direction.

Layer zero alone accounts for 47.07 of 47.28 ms and 338.43 of 338.43 ms of the fixed-order penalty against the oracle. The long trace contains 927.91 ms of layer-zero auxiliary command durations, yet freezing all layer-zero and matrix intervals removes only 31.15 ms from the 1,112.50 ms free-auxiliary ceiling. Much of that apparent cost already overlaps other commands. The trace cannot attribute it to a particular kernel.

**Transfer sensitivity.** Applying only the best fractional changes to separate AC-02 averages would turn 8.255 and 45.091 s into 8.003 and 44.616 s, or 22.45% and 17.77% below AC-02 originals. Neither estimate reaches 30% or 60%. These are different requests and instrumentation regimes. No observed request saved these amounts.

## Capacity and a falsifier

The boundary model counts an input hidden row as 10,240 bytes, K/V together as 4,096 live or 1,152 packed, and a SwiGLU channel row as 34,816. It counts normalization input and output, K/V to packed, old packed reads and current live reads to dense expansion, and two inputs plus output at standalone activation. These selected transfers total 52.60 and 118.93 decimal GB. Dividing by summed auxiliary durations gives 126.2 and 58.3 logical GB/s. Aliasing, extra transforms, caching and sharing bandwidth with matrix reads make these unsuitable as physical traffic measurements.

With separate named boundary tensors, inputs retained during dispatch and immediate release afterwards, the fixed-order peak payload rises from 224.0 to 400.0 MiB and 187.6 to 267.4 MiB. Residual and post-normalization values persist as required. Cache capacity, model pages, lazy temporaries, allocator pools and driver scratch are outside this proxy. AC-02 sampled peaks of 9.53 and 10.95 GiB do not prove a combined peak below 12 GiB.

A 3% improvement requires 259.40 and 1,348.95 ms against the two instrumented waits. The short oracle allows only 4.03 ms in total additional cost (51.7 µs per layer pair). The long oracle needs another 875.37 ms, or 1.98% less occupied time **beyond** the pair optimum. Reconsider only with independent evidence that overlapping other work actually shortens occupied matrix intervals by that amount while meeting the short budget. A future decision would still require counterbalanced clean whole requests, matched 64 IDs and active cache bytes, unchanged quality and zero reuse, no swap and a bounded allocation plan. This offline result authorizes no launches.
