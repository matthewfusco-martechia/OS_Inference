# One fresh G64 request with adjacent attention and feed-forward rows

**Hold reader integration.** The first useful physical decision, conditional
on the numerical predecessors, is whether four serial bands can afford
their split at 8K. The other immediate risk is that the compact graph
changes the arithmetic of the observer. Both require separate checks.
There is no verified speedup, build, model, device entry point, launch
grant or scheduled job here.

Run the three offline checks from this directory with Python 3.10+.
Use --repo to select another verified research checkout. The default is
the root two directories above this folder.

~~~sh
python3 -I -B -S test_wave.py -v
python3 -I -B -S source.py | shasum -a 256
python3 -I -B -S budget.py | shasum -a 256
~~~

Expected digests are 73c0a76a4e20b2fdf0cae6c4c8f807531f26d41676151105ef3ec9b3c4463eea
and 74202e29ffa61b3331f2ce64b9b0a1cc741bbaafc040dd9fc6e371d7465d2210.
The generators read public sources and command summaries only. Numerical
events and private generated headers are outside this check.

A separate local check read the two original packed projection helpers
from the registered M5 source. Both the ordinary and vector forms passed
the forward and reverse source checks in `verify_helper`. The identical
5,279-byte inputs produced identical 5,464-byte fragments. No shader was
compiled and no accumulator value was measured. The public tests use a
synthetic template.

## One history block, two interfaces

[source.py](source.py) renders four disabled Swift fragments in memory,
separately per length. Each uses the corresponding reviewed MixedBands or
MixedLongBands kernels, GridContract map, BandPacked and ShortSources or
LongSources. Long also uses LongFusion, LongCapture and M5UnifiedPair.
The OSC_READER_WAVE_DRAFT compilation condition is absent from every
reader. Only the dry fragments are proposed. No main or registration
is provided.

1. Preserve the AC-02 model, YaRN, masks, exact affine4 G64 operation,
   physical pitch 9728 / 33792, 40 layers, 4 × 2048 / 16 × 2044 chunking
   with one last ID held out, and all existing QKV and RoPE. Chunk zero,
   layer 39, singleton, decode, app and fallback remain the original paths.
   History chunk indexes start at one. No sharing, saved rows from another
   request, grouped prefill, sliding windows, K32 or 16-bit cache is eligible.
2. At **32K**, the seam is after q in
   [M5Unified.forward](../../Review/scripts/first_read/M5Unified.swift#L126).
   The pinned [fusion transform](../../Review/scripts/first_read/m5_unified_fused.py#L103)
   changes gate/up. Use the actual registered m5attnl source in a future
   isolated build. Replace the entire updateAndAttend through final
   hidden assignment for each selected history block. Inside its
   single append closure appendOnly once, require offset == start + m,
   and call [convert](../../Review/scripts/first_read/M5AttentionNext.swift#L142)
   once with resident, all six packed planes, the original current K and V
   and start. Pass the two token-major outputs, each [1,end,8,128].
   Do not call the ordinary attention before this path. Forward must
   propagate errors to the request owner.
3. At **8K**, [m5extended](../../Review/scripts/first_read/m5_extended.py#L59)
   sees leaf products while model.prepare owns SDPA. Replacing just
   o_proj is too late. First isolate a full-width bridge using the same
   Qwen forward and effective QKV/O modes. Its append closure calls
   ChunkKVCache.update(keys:values:) once, preserving its full history
   expansion and live BF16 overwrite and returning head-major
   [1,8,end,128]. The public cache example is in
   [PromptReader](../../Review/Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift#L261).
   It illustrates the ownership boundary only. The actual parent bytes
   must match [TimedState](../../Review/Research/ProjectTimedState/stage.py#L143).
   Require bridge equivalence to m5extended and keep that unchanged binary
   as a separate comparator. If the bridge moves the clocks, charge the
   entire difference against m5extended.
4. In [Layer.swift.in](Layer.swift.in) supply the current hidden, full Q,
   loaded post-attention RMSNorm, original scale and packed O, gate, up,
   down in that order. Arm S executes four serial bands. Arm M takes
   the first attention alone. For each of the first three 512-row bands,
   O, residual and norm must precede the mixed grid. This grid computes
   the current gate/up and next attention independently. The current
   down depends on its activation. The next O depends on the other
   output. Neither depends on an inter-group signal. Keep all 128 lanes
   on the same branch with 18 KiB of packed scratch. MLX still determines
   issue order and resource use. No internal host synchronization is
   added to the compact graph.
5. Consume the last pending attention exactly once. Use the ordinary
   band projection path for the final 512/511 or 508/507 rows. The last
   tile has 64/63 or 60/59 valid rows. Only the attention store rebases
   the absolute Q tile. Rejoin four hidden slices once before the next
   layer. Preserve the normal chunk drain and native handoff. Audit the
   physical operations separately from logical calls. Per request expect
   117 / 585 changed blocks, 351 / 1755 mixed grids, 117 / 585 standalone
   seeds and as many final standalone gate/up groups of calls. Count all
   160 / 640 bulk layer appends, one per layer and chunk, plus the
   original singleton. Never report old projection counters for new work.

## Minimum proof before timing

* Require authenticated, complete successful operator gates through both
  mixed lengths, their common serial predecessors, short attention and
  host owner proof. Independently authenticate the original kit, parent
  inventories, compiler, reader, checkpoint and AC-02 request identities.
  The public wrappers and a dry hash cannot satisfy any of these gates.
  Fail closed on unknown grant, stride provenance, memory headroom, aliasing,
  alignment or cancellation. Full Q must have trailing strides [128,5120,1].
  The K/V pitches are [end×128,128,1] and [1024,128,1] respectively. The
  draft assumes these exact lazy producers and contiguous weights and norm
  output. An unresolved stride or ownership proof blocks reader use. An
  extra evaluation or copy to guarantee it must be counted if introduced.
* Compare all 3 / 15 history shapes at fixed layers 0, 19, 38 first with
  one immutable, authenticated input per case. Demand exact full U, serial
  S and mixed M control, compact and tapped outputs. For 8K add the new
  compact grid to the numerical review. It drops only the guard, poison,
  owner tags and auxiliary stores. Preserve the existing protected probe
  as an independent prerequisite. Any changed word, compile refusal,
  resource violation or partial attempt stops this branch.
* **Same-call FP32 evidence.** The earlier 8K probe has a separate FP32
  grid. Here WaveTap clones just the named packed helper, gives it an
  additional FP32 destination and stores the original Dtile before its
  BF16 store, including the safe final tile. Keep the original helper
  and K16 carries. For short mixed gate/up, choose the raw destination
  using the same owner as the live BF16 destination. At 32K retain
  the fused observer before both BF16 casts. Use LongCapture for standalone
  fused calls. Verify those anchors in the real pinned packed header,
  including both vector and ordinary variants when used. The CPU inverse
  fixture exercises an invented helper only. No compiled ABI is asserted.
* For U, route the identical full-width inputs through the full-size
  WaveTap and LongCapture observer in a detached audit. For S and M use
  tap=true with a mandatory consumer and compare every O, gate, up and
  down FP32 bit (including signed zeros) against that U observer. Require
  finite words, positive FP32-only residual bits per product and slice,
  full count equal to the band sum, and matching BF16 casts. For fused
  gate/up independently check the BF16 casts and compiledSiluProduct
  against standalone projections and the live activation. Use tap=false
  with a consumer to recheck all seven BF16 boundaries and join against
  the actual unmodified U. The compact launch cannot expose its internal
  FP32 bits. A different observed launch cannot certify them or any
  intermediate K16 carry. If literal observation of compact FP32s is
  mandatory, keep the observer in the measured path and charge it, or stop.
* The audit consumer and real reader binding are deliberately absent.
  A full M audit would write 43.18 / 215.49 GB of logical FP32 results.
  Consume per band during detached checks and retain only the required
  comparisons. Keep separate diagnostics, timing, peak, and failure
  denominators. No observer clock is eligible for speed credit.

## Critical path and investment rule

[budget.py](budget.py) replays the pinned [BlockCost](../BlockCost/plan.py)
interval partitions, [AC-02](../../Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json)
and [RequestSchedule](../../Review/Research/ProjectRequestSchedule/README.md).
Instrumented dictionary command fractions are transferred to the clean
prepared first-ID means. This is a sensitivity assumption. No overlapping
unrelated command earns credit. Costs below are modeled except the AC means.

| Quantity | 8,192 | 32,704 |
|---|---:|---:|
| Measured current mean, seconds | 8.255 | 45.091 |
| Exclusive original history-block fraction | 68.23% | 85.28% |
| Current wait to save for a 3% follow-up, ms | 247.64 | 1,352.74 |
| Required M block cut vs U | 4.397% | 3.518% |
| Required cut vs S if S costs 3% more | 7.181% | 6.328% |
| Extra M matrix and attention grids over U | 1,053 | 5,265 |
| Materialized hidden join, one read and write, GB | 4.907 | 24.488 |
| Prior favorable whole gain after 3% split tax | 2.71% | 3.52% |
| Remaining gap to 60% even with free independent overlap, s | 3.344 | 14.689 |

An M block requests 14 / 13 matrix and attention grids versus U's 5 / 4
and S's 20 / 16. These counts exclude add, activation, norm and join and
do not measure Metal command buffers. The only proposed gain is filling
unused execution capacity across attention and gate/up. No matrix work
is removed. Even the optimistic unchanged-branch model, taking full
raw credit for independent progress, saves at most 9.47% / 19.29% of
current. The previous dual-stream rate instead projects +1.38% / −1.75%.
These estimates apply to the proposed schedule. They do not establish a hardware limit. A sustained
60% reduction would require a different service rate across all major
operations. BlockCost estimates 2.20× common service for all five.

At the favorable hot rates only 147 / 1,415 ms remain above a 3% cut.
If one fully exposed join per changed block runs at an illustrative
200 GB/s, the remaining budget for **all** new overhead averages
117 / 246 µs per extra grid. This excludes any further cold refills,
JIT compilation and retention pressure. Logical bytes are neither DRAM
measurements nor simultaneously resident allocations. Profile distortion,
lazy lifetimes and the sampled peak cannot bound actual headroom.

## Stop sequence

1. Start with 8K. Stop if exposed serial overhead exhausts the favorable
   2.585% / 3.589% split budget and no independent evidence shows the cost
   disappears in M. Retain every negative outcome. Do not use a speedup
   versus S alone.
2. A future isolated block comparison must include O through final
   residual, all attention, rejoin, allocations, launches and completed
   work, beginning at the unchanged dense input boundary. Use all
   permutations in the fixed order in budget.py per history start then
   layer 0, 19 and 38. Include initialization and outer costs separately.
   Supply screen(x,rows,extra_ns) with each length's inputs() row, and
   a complete list of (layer, history_start, order, elapsed_tuple_ns).
   It checks only sensitivity. Use summed per-case medians overall and
   separately for each relative M/U and M/S order. Require M faster than
   S and projected savings against U above the 3% floor in every stratum.
   Pass additional exposed per-request overhead outside the block once.
   Never double-charge a measured join or assume an unknown overhead is zero.
3. Only then propose full independent matched processes using both seen
   AC-02 documents per length in both orders. Preserve the original,
   current, any bridge control and candidate. Require at least 3% lower
   prepared TTFT versus current at each length and order with no
   document regression, zero reuse, identical 64 forced IDs and matched
   240-plane G64 roots over active n and n+63 rows after drain. Preserve
   authority, charging, 12 GiB strict cap, no swap, memory, AC and
   cancellation guards. Keep the original 15/16 and 4/16 field results
   and every failure visible. Neither the forced endpoint nor an early
   ID establishes a correct natural answer. Charge setup, first visible,
   decode, drain, audit and exit separately. On an unsupported optimization
   a safe untouched request can use the verified ordinary reader. If
   capacity is unsafe defer. After mutation abort, drain and invalidate
   the request on failure. Never re-enter the same cache.
