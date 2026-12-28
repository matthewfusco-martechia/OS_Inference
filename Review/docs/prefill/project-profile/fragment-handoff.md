# A private BF16 activation layout between two Metal kernels

This experiment tests whether the fused gate/up and SwiGLU kernel can feed
the down projection in its native operand layout. It targets Qwen3-14B
affine4 on the 48 GiB M5 Pro. The installed engines, public API, cache
format, model and app stay unchanged.

## Why test this boundary

The [packed projection study](../m5-packed/README.md) improved the seven
products. [Fused activation](../m5-unified/README.md) helped at 32K, while
8K kept separate products. Subsequent [weight loading](../low-precision/README.md)
and [workgroup order](../scheduling/README.md) changes lost the paired
M5 comparisons. [CPU splits](../balance/README.md) and dense down
projections changed BF16 values. The [resident arithmetic test](hot-tensor.md)
showed little benefit from retaining cooperative tensors across K steps.
Here only the intermediate layout and its two accessors change relative
to the resident-fused control. Weight loads, threadgroup order, matrix
instructions, reductions and the exact activation expression stay fixed.

The paired AC traces give the following planning figures. The command
share sums durations and can include overlap. The next two columns merge
overlapping Metal command intervals in each selected group.

| Prompt IDs | FFN command share | FFN union | Down union | Useful down TOP/s | Saving at hot helper rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 67.94% | 5.865 s | 1.909 s | 29.83 | 0.088 s |
| 32,704 | 48.84% | 22.373 s | 7.431 s | 30.59 | 0.177 s |

The last column assumes the down projection could match the 31.31 useful
TOP/s of a repeated-operand helper, holds all other costs fixed and scales
the down interval by clean TTFT divided by profiled TTFT. Real operands
and packed weights have additional costs. Neither a hardware peak nor a
confidence limit follows from this comparison. The optimistic floors at
zero down cost are 6.54 s and 39.21 s. Even the entire short FFN would need
a 6.21× rate increase to reach the earlier 3.62 s target by itself. At
32K removing the entire FFN would still miss 19.54 s.

Reproduce the figures with the directory containing the verified AC
studies `tail-8192`, `tail-32704` and `hot-01`. The script pins all three
summaries and replays the two command traces.

```sh
python3 -I -B -S "$SRC/project_frag_budget.py" "$EVIDENCE"
python3 -I -B -S "$SRC/project_frag_test.py"
```

## Kernel contract and cost

Every producer SIMD group owns 16 rows and 32 activated channels. Each
16 × 16 fragment occupies 32 consecutive vectors of eight BF16 values,
one per lane. The consumer accesses the same lane directly, in the same
K order as the original two row-major four-element vectors. The old and
new source-level down loads per chunk and layer are 713,031,680 vec4
terms and 356,515,840 vec8 terms across 80 output panels. Both represent
5,704,253,440 logical bytes. This excludes the final speculative reload
and makes no assumption about compiler vectorization, physical traffic,
cache hits or instruction issue. A vec8 may still lower to several loads.

The producer keeps its existing clamped input row for the last incomplete
fragment. Its private image has 2,048 rows. The down projection trims the
extra rows before residual addition. There are at most five such rows per
chunk and 225,280 added logical bytes across both buffers. There are no
additional threadgroups, conversion passes or changes to RoPE, history,
layer 39, the final input token or decoding. An unsupported call returns
before creating either kernel output, leaving the full parent FFN path
available. Strict runs require every layer and tail to use the handoff.

## Synthetic gate

The first `fragprobe` attempt at revision `9e1faf1` failed during runtime
Metal compilation, before any timing. The compiler rejected the reserved
MSL keyword `fragment` as a pointer name at lines 177 and 194 of the
generated `M5UnifiedFusion.metal`. The first receipt was
`89a40df6dbadc29547b72f18ee956c3ef5eec4a4abd3d6d1cd32d2aff55c54ea`.
Keep the failed registration, stage and outputs intact. Revision 2 uses
`activationTiles` at both declarations and all three accesses. It also
checks both generated functions for the reserved word and uses distinct
kernel names, build paths and registration version. The arithmetic,
fixtures, schedule and thresholds are unchanged.

Use the private pbench setup and environment from the
[profiling recipe](README.md). Set `SRC` to the absolute `scripts/first_read`
directory, and `SCREEN` to a new private output directory for the second
attempt. Register again to obtain a fresh `REG`. Execute builds
and trials under the existing single-device queue on AC. Each measured
launch requires the queue's two flags and an idle device. The scripts do
not acquire a second lock.

```sh
python3 -I -B -S "$SRC/project_frag_stage.py"
bash fragprobe2/build.sh
REG=$(python3 -I -B -S "$SRC/project_frag_probe.py" "$SCREEN" --init)
python3 -I -B -S "$SRC/project_frag_probe.py" "$SCREEN" --pin "$REG" --run
```

The stage checks m5attnl and its diagnostic parent, then writes scratch
sources to fresh destinations only. The SHA-256 of `m5frags2-stage.json` is
`34de9ad3c4e0faf6769d2d56d3610f0e1210d806a82725038199c253ee6c3db7`.
The common probe and engine kernels have identity
`b01cd9502a15f4aa579dd6b5b61e73e4007a80d414e90061058ff3841a226751`.
Retain the printed registration and the result's `evidence_sha256` as
`HASH`. Replay uses only source and the three synthetic records.

```sh
python3 -I -B -S "$SRC/project_frag_probe.py" "$SCREEN" --pin "$REG" --evidence "$HASH"
```

The bench generates three affine4 gate/up/down weight sets and BF16
activation matrices at gains 1, 0.125 and 8, across 2,048, 2,047, 2,044
and 2,043 rows. It checks every BF16 word against MLX quantized products
and compiled SwiGLU. Independent reshape and transpose restore the private
activation including all clamped rows. The test includes six unsupported
input checks per shape. Any mismatch, missing shape, guard failure, sleep
gap or swap-out disqualifies the screen.

After a warmup, each shape runs all six orders of separate, fused and
fragment FFNs. Each timing covers MLX graph construction, dispatch,
execution and stream completion. Comparisons, hashing, fixture generation
and allocation-counter reads stay outside the clock. Results are elapsed
host times and allocator increments. The microbenchmark cannot establish
a process memory limit, GPU-only duration or end-to-end speedup.

For each length use three full chunks plus one tail at 8K, or fifteen
plus one at 32K. Compare the weighted medians across all seeds. Require
at least 1% shorter duration, at least four of six shape wins and at least
two of three full-row wins against fused. At 8K require all three tests
against separate as well. Stop at any length whose `advance` is false.

## Conditional first reads

Only after passing the synthetic gate, build the private executables once.
For each passing length set `N` and use a fresh `OUT`. The paired runner
pins the synthetic evidence, staged inputs, executable identities and
prior strict scorer. It checks the complete gate again on every launch.

```sh
bash buildm5frags2.sh m5frags2
bash buildm5frags2diag.sh m5frags2diag
PIN=$(python3 -I -B -S "$SRC/project_frag_run.py" "$OUT" --init --length "$N" \
  --screen "$SCREEN" --screen-pin "$REG" --screen-evidence "$HASH")
"$PY" -I -B "$SRC/project_frag_run.py" "$OUT" --pin "$PIN" --index "$I"
python3 -I -B -S "$SRC/project_frag_run.py" "$OUT" --pin "$PIN"
```

Run each index in order from 0 to 11 at 8K or 0 to 8 at 32K. Replay once
after the last index. Separate dictionary audits require exact active
cache digests and 64 predictions, including the unset-mode fallback.
Timed runs use the dictionary and logbook with reversed build order,
forced 64 IDs, fresh caches, zero swap-outs and strict process sampling.
The candidate marker appends `fragments 156 39` or `fragments 624 39` to
the resident-fused marker. At 8K the comparison to the m5attnl bridge
isolates the handoff. The comparison to m5extended also changes history
and fusion. At 32K m5attnl already serves both roles. Only two document
wins against each applicable control with sampled peak below 12 GiB
warrant replication. No selection or release follows automatically.
