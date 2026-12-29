# Can expanding gate and up projections once per layer reduce first-token latency?

**Retain packed execution.** Even with free expansion, the published
arithmetic rates miss the goal when gate/up and attention share one
arithmetic resource. The 8K case also misses under the stricter overlap
accounting when the earlier measured dense consumer gets an independent
engine. Only the hypothetical independent-resource scenario looks promising
at 32K. There is no evidence that the M5 Pro can supply that second service.

Use Python 3.10+ from the repository root. These checks read only published
sources, aggregate records and command intervals.

~~~sh
python3 -I -B -S Research/ResidentRate/test_resident.py -v
python3 -I -B -S Research/ResidentRate/resident.py | shasum -a 256
~~~

The output digest is 2f4466c385e490f20574001ec3b1efac786e4b845497874b53558477402e588a.
No data, binary or hardware access outside that checkout is needed.

## What changes

Consider a bounded **GPU** materialization of gate and up weights. Keep the
4-bit checkpoint, 39 full layers, G64 active cache, zero reusable rows,
one held-out prompt ID and unchanged final layer and decode. Process windows
of consecutive chunks layer by layer. Within a layer expand its pair once,
consume at each original chunk boundary, join and recycle. One full window
reduces explicit unpack multiplicity from 32 row tiles × 4 or 16 chunks to
one. The old FreshPipeline sensitivity prepared every chunk on a CPU.

Keep K16 ordered FP32 carry, the high-nibble scaling and BF16 rounding in
Review/scripts/first_read/m5_packed_source.py and the actual short standalone
or long fused epilogue in m5_unified_fusion_source.py. Leave down packed.
The earlier generic dense down changed words on all twelve shapes. Every
chunk keeps its own current BF16 rows and receives only earlier quantized
history. Its attention ends before the next append can modify this cache.
Its own O and post norm precede its gate/up. Prior chunks' post norms can
wait for the consumer while later attention advances. Join before the next
layer. No gate outputs, softmax state or history come from another request.

## Evidence and test

The pinned Research/BlockCost/plan.py rechecks the AC-02
controls and separate GPU command traces. [resident.py](resident.py) uses
the union of stages 4 and 7 once. Leave every other interval fixed. Scale
the fraction to current AC-02 means including wrong answers. Each pair of results uses the inclusive union first and then only intervals exclusive of other work. Keep the historical 30% and 60% denominators.

| Item | 8,192 | 32,704 |
|---|---:|---:|
| Measured original → current, s | 10.320 → 8.255 | 54.256 → 45.091 |
| Modeled remainder outside both stages, s | 3.531–3.578 | 13.997–14.711 |
| Gate/up and causal QK/PV useful TOP | 140.686 | 881.829 |
| Required combined useful TOP/s for 30% off original | 38.10–38.58 | 36.77–37.90 |
| Required for 60% off original | 235.71–255.78 | 114.44–126.13 |
| Conditional current saving at separate hot rates, serial | 4.77–4.20% | 8.66–7.08% |
| Fraction of ideal two-engine overlap needed for 30% | 81.94–87.96% | 24.44–29.88% |

The 60% target requires 4.128 s at 8K and 21.702 s at 32K, including the rest of the request. The 30% cutoff is an intermediate screening threshold. Both use the frozen baseline.

The rates are service requirements. Useful work counts two operations per
multiply-add, valid query/key pairs and no padding. To price a real shape,
charge 32 × 64 projection rows per chunk and 64 × 32 attention slabs through
the last visible key of each tile. At 8K the slab schedule is a proposed
equivalent of MLX SDPA. Keep all 40 query heads, eight KV heads and the
original causal mask. Review/Research/ProjectArithmeticRates supplies the isolated
GPU medians for K5120 projections, QK and PV at 32.55, 32.93 and 32.16 TOP/s.
They reuse small panels. They do not measure a hardware limit, concurrent
throughput or the full reader. The calculation grants all expansion, issue
overhead, softmax and the long fused activation for free.

For attention times A and gate times G in one window, the single-resource
time is their sum. The ideal independent time with chronological issue is
max over j of sum(A through j) + sum(G from j). The recurrence and an
independent exhaustive small test enforce this precedence. The saving
relative to the sum is the available overlap. Charge the rest of the
reader once. This estimates a whole-request scenario with a fixed remainder,
without adding the earlier mixed-grid forecast a second time.

**The measured consumer makes the 8K problem sharper.** The prior
ProjectFreshPipeline aggregate has a 23.251 / 23.304 ms preexpanded gate/up
pair versus 23.230 / 23.235 ms packed or fused. They use separate sessions
and earlier synthetic activations. Use the former uniformly as a proxy,
keep the favorable hot attention rates and grant full independent overlap.
At 8K the entire allowance for expansion, joins and all added work is
**+12.80 ms to −34.03 ms**. Exposing the full 17.815 GB preparation charge
in the favorable case would require 1,392 logical GB/s. Hiding it would
need a separate demonstrated mechanism. Neither value is measured bandwidth.
The prior full-K producer in mtx-02 took 74.12% / 77.67% longer and included
a different consumer. Dual-01 measured isolated savings of +0.67% / −0.67%
on different, partial work. Neither measured this proposal.

## Memory and retirement

* One pair has 178,257,920 BF16 coefficients, 340 MiB. Holding 39 pairs
  across the original chunk-major traversal requires **12.95 GiB** of
  expanded operands alone. A fully resident all-layer copy violates the
  strict 12 GiB limit unconditionally.
* Windowing keeps one pair. At maximum overlap, the dedicated buffer stress
  model adds one hidden-width array per extra chunk plus one for each
  pending post norm beyond the first. The four- and sixteen-chunk windows
  add 460 and 719.26 MiB including the pair. Adding these to the AC samples
  leaves 2,072 and 356 MiB. A second long prefetch pair leaves just 15.85
  MiB. Sampled peaks do not prove a bound. Driver, scratch, cache reserve,
  allocation lifetimes and pressure still need independent verification.
* At one RHS fetch per row tile, dense consumer reads rise from
  0.501 / 2.002 TB packed to 1.780 / 7.119 TB logical. The window saves
  conversions while adding reads. Physical transactions remain unknown.

Do not start this reader trial on existing evidence. Reopen only with an
independently demonstrated concurrent service or faster exact primitive
showing the required rates **including** expansion, conversion, joins and
activation on real shapes in both orders. Require ordered FP32 prefix and
BF16 equality, unchanged live K/V, all 64 predictions, exact post-prompt
and active bytes, matched quality and whole requests, strict memory and
no swap. Unsupported work keeps the original route before mutation. After
mutation discard on error, with no second inference. This study grants
no dispatch, memory, hardware or performance authority.
