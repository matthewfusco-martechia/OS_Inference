# Can one CPU worker hide a whole feed-forward block?

**Hold the existing readers.** A whole-chunk handoff could reach the 30% checkpoint only under demanding arithmetic and overlap conditions. It cannot deliver the 60% target on this schedule. The public inputs here establish no SME performance, accumulator equivalence, memory admission or authority to launch.

## Offline reproduction

From the Performance checkout, use Python 3.11+ and the standard library.

~~~sh
D=Research/WholeChunkOverlap
python3 -I -B -S "$D/test_overlap.py" -v
python3 -I -B -S "$D/overlap.py" | cmp - "$D/report.json"
~~~

[report.json](report.json) pins the reviewed source and public measurements. The [parent comparison](../../Review/Research/ProjectMatrixParity/trial.py) checks the synthetic generators, original helper and capture files. No hardware result is supplied by default. If a completed or stopped comparison is published later, pass its **records** directory and both independently authenticated SHA-256 values. The adapter calls only the parent's offline replay.

~~~sh
python3 -I -B -S "$D/overlap.py" --parity "$RECORDS" "$PLAN_SHA" "$EVIDENCE_SHA"
~~~

Invalid, incomplete or changed inputs fail verification. A valid report of an adverse outcome is a successful replay. Read `parity.decision`. Missing evidence, interruption, changed power or swap activity blocks further work. An oracle failure or **any** Metal/SME prefix mismatch retires this numerical path. Only agreement on all 10 cases, 1,433 K16 steps and 733,696 FP32 words per arm, including zero signs, on AC with no swap-outs permits considering an isolated packed arithmetic check. A digest alone cannot attest to capture provenance. Even agreement gives no whole-reader or timing credit.

## Schedule and exactness

The [seven-role 8K route](../../Review/scripts/first_read/m5_extended.py#L63) and [long forward](../../Review/scripts/first_read/M5Unified.swift#L103) have independent feed-forward rows after their layer's attention. Keep each original 2,048 or 2,044 row chunk, the one-row-short final bulk chunk, and the held singleton. Group consecutive chunks into fixed windows of lengths **[4]** or **[3, 3, 3, 3, 2, 2]**. Process a window through all layers before the next window.

1. In layers 0–38 Metal handles the first chunk through post-attention normalization. It owns all positions, masks, live BF16 K/V and append-only affine4 G64 history. At each layer the offset must be exactly the sum of previous live rows. Publish that chunk's KV before any later chunk can attend.
2. Fence its normalized BF16 input. One independent worker owns that chunk's **entire** gate, up, SwiGLU and down. Metal processes subsequent chunks in that window and layer in order, using the original complete forward. No split K, shared writer, FFN intermediate transfer or cache access by the worker. Join and add the lead residual in its original precision before advancing the window to the next layer.
3. Preserve layer 39's K/V-only bulk path, then the final singleton and ordinary decode. Require the original capability, geometry, authorization, capacity, cancellation and fallback checks. Select stock before mutation on any unsupported case. After mutation, drain both owners and discard unpublished state on failure. Never rerun against touched state.

This differs from [splitting columns inside an FFN](../../Review/Research/ProjectColumnSplit/README.md) and [two streams on one GPU](../../Review/Research/ProjectDualStream/README.md). The early FFN result is independent of later queries at that layer. No document or cross-request prefix match is assumed.

[arithmetic.py](arithmetic.py) checks scalar fixtures with at most one selected affine4 term per K16. It checks 320 + 320 + 1,088 FP32 prefixes, including a group seam. Rounding a carried sum of 1 + 2⁻⁹ to BF16 before subtracting 1 erases the final nonzero value. At gate 1.25 and up word `3f9f`, omitting the BF16 SiLU cast changes activation `3f9b` to `3f9a`. These are witnesses on finite data. They do not emulate the device reduction or transcendental.

For a future isolation test, require the exact original affine unpack, ordered FP32 K16 carry, BF16 projection outputs, rounded sigmoid, SiLU, product and down. A 128 KiB table could store the SiLU word indexed by gate bits. Generate it with the actual route-specific epilogue, charge generation, and compare all 65,280 finite codes, including ±0, to an independently captured original table. The byte checker tests that contract only. The [long epilogue](../../Review/scripts/first_read/m5_unified_fusion_source.py#L41) rounds SiLU before multiplication. The short MLX call must independently establish the same separable boundary. An unverified short cast, nonfinite input, unsupported subnormal or single changed prefix, activation or output word stops this proposal.

## Cost and minimum falsifiers

| Quantity | 8,192 | 32,704 |
|---|---:|---:|
| Measured AC-02 original → current first ID, s | 10.320 → 8.255 | 54.256 → 45.091 |
| 30% / 60% below original, s | 7.224 / 4.128 | 37.979 / 21.702 |
| Modeled exclusive FFN cost, s | 5.400 | 21.884 |
| Lead FFN transferred, s | 1.295 | 8.180 |
| Joins | 39 | 234 |
| Modeled first ID with free worker and handoff, s | 6.960 | 36.912 |
| Minimum uniform worker TOP/s for 30%, perfect overlap | 6.757 | 11.083 |
| Corresponding per-call service budget, ms | 162.09 | 98.63 |
| Overlap needed at 15 TOP/s, 2% slower GPU, 50 µs/join | 95.32% | 99.52% |
| Same case with 75% overlap, modeled seconds | 7.803 | 42.091 |

The [AC-02 means](../../Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json) include all four observations per arm, both orders, zero reuse, 1,024 matching predictions and four separate cache audits. Scores stay 15/16 and 4/16 fields. The [8K](../../Review/docs/prefill/project-cycle/evidence/tail-8192/verified.json) and [32K](../../Review/docs/prefill/project-cycle/evidence/tail-32704/verified.json) instrumented dictionary waits differed from their clean partners by +3.00% and −4.28%. The calculation transfers their interval fractions to these AC means. This assumes stable service under a changed schedule. It neither measures execution overlap nor bounds silicon performance. It does not establish latency to a correct stop. The [separate completion audit](../FreshRequestCost/README.md) keeps launch, generation, wrong answers and other cache formats separate.

[overlap.py](overlap.py) sweeps actual start/end clocks per layer and chunk, crediting only intervals with a single active bulk command. All overlap, gaps, nonmatrix work and the standalone 8K activation remain charged. Nineteen fully covered long commands therefore earn zero transferable time. The long gate/up interval includes activation. Each worker call costs 6 × rows × 5,120 × 17,408 useful operations, counting two per multiply-add. Include panel preparation, conversion, activation and output stores in measured service.

For each window and layer, add the GPU lead cost through post-attention projection, then add G + H − f × min(G,H) plus join cost. G is later GPU bulk work and H the complete CPU call. GPU slowdown applies to both occupied GPU legs. f is the fraction of possible overlap. Charge the fixed remainder once and add any new setup. The sensitivity cases start with zero setup. At 15 TOP/s, 2% GPU slowdown, 50 µs/join and perfect overlap, just 133 / 80 ms remain for **all** new setup and unpriced costs. At 32K a 3.09% GPU slowdown alone exhausts the 30% margin even with instant assistance.

Require shared immutable weights. A second packed copy of 39 FFNs costs 5,865,799,680 bytes. The hidden states for the extra live chunks alone require 60 / 39.9 MiB. The input plus down result at each boundary totals 1.636 / 9.796 GB per request. A separate copy sensitivity charges one read and write at 200 GB/s. These are logical volumes, with no DRAM measurements. Retained residuals, scratch, driver and allocator peaks still need accounting. Preserve the chat reservation and 2,560 MiB KV budget, a process peak below 12 GiB, no swap-outs, and all poll guards. AC samples cannot guarantee headroom.

Stop if the measured packed service misses even the perfect-overlap floor under the stated uniform-rate model. If it clears that screen, price actual per-layer durations and both owners' clocks on the paired windows, including interference. Reject a missed 30% model threshold at either length before a reader trial. Only a later counterbalanced same-device whole-reader check can establish a gain. Require every original forced ID, canonical active prefill and final history bytes, natural answers through stop, unchanged scores, cancellation and fallback. Preserve all losses.

## Why 60% needs another resource

At 32K deleting **every** FFN interval, even shared intervals, still projects 22.656 s. The chosen handoff misses 60% by 2.832 / 15.210 s. A separate joint scenario assigns overlaps among five bulk stages once using [SpeedFrontier](../../Review/Research/ProjectSpeedFrontier/frontier.py#L88). Even doubling all projections and causal attention gives 4.381 / 23.654 s. Meeting 60% takes 2.140× / 2.200× joint service. At 2.25× projections it still requires 1.640× / 2.120× causal attention including softmax and history work.

One falsifiable alternative is [whole output groups](../../Review/Research/ProjectHeterogeneous/README.md) on a second *independent* ordered resource. Assign five of eight complete KV groups and all their queries, corresponding QKV columns, 3,200 O and down outputs and 10,880 matched gate/up channels. Keep every reduction on one owner and join after each stage. The model independently checks the earlier idealized 50 µs join calculation. Half the outputs on each side cannot reach 60% even with a free helper. At five eighths, the second resource needs 41.511 / 41.056 useful TOP/s including attention. No such measured path is established. Ordinary CPU matrix agreement would say nothing about exact online softmax, PV ordering or independent throughput.
