# Adjacent bands at 32K

**Keep the ordinary reader.** This is an optional numerical experiment on a
single synthetic block. No checkpoint, measured result, dispatch permission
or timing claim accompanies it. A failed or missing dependency stops here.
Nothing in this directory builds or starts a process on its own.

From this directory in the research tree, with Python 3.10 or later, run

~~~sh
python3 -I -B -S test_grid_long.py -v
python3 -I -B -S check.py
python3 -I -B -S stage.py
~~~

All three accept --repo pointing to the reviewed checkout. The dry stage
must report 710c8d8a114c44c58dd6ae54c91f14cd760eae33af42cc2ebfdd8da2d6237202.
Its source identity is c51aeb602aa23d0ee8818633f76179066361de3cdaf225dd02b3fb4f81678604.
Dry generation reads the pinned public sources into memory. Tests use
fabricated counters to exercise the validators, including three previous
numerical replay functions. They cannot establish physical equivalence.

## Controlled change

Reuse all 15 history shapes and synthetic inputs from [LongBands](../LongBands).
Begin with (30660, 2043), then (2044 × c, 2044) for c from 1 through 14.
Each history uses six complete affine4 G64 planes at pitch 33,792 and
uncompressed current BF16 rows. Preserve absolute query tiles, full
lengths, causal diagonal and increasing K32 attention slabs. Require Q
strides ending [128,5120,1] and token-major K/V strides [1024,128,1].
Keep O in nax64 order and down in naxlocal64 order.

* U is the full resident-fused block, checked against independently
  expanded MLX causal attention. S uses the four existing serial bands.
* M shares S's standalone first attention. For bands 0, 1 and 2, compute
  O, residual and RMSNorm at local row zero. A single observed grid produces
  the current 512 activated rows and the **next** band's attention. Use
  those activation words in down and that attention in the next O.
  Finish the last 507 or 508 rows with the ordinary band projections.
  Retire the pending value exactly once. Compare S and M independently
  to U at all boundaries and after joining the four hidden slices.
* The [GridContract](../GridContract) owner splits 4,672 groups uniformly
  by group into 320 attention and 4,352 fused groups. Attention receives
  the global tile and full Q. Only its destination is rebased. The fused
  projection uses the original 544-column swizzle with the same 32
  channels for gate and up, the local 512-row input and the original K16
  order. The projected row count never takes the later ragged length.
  Each group uses four SIMD groups of 32 lanes. One 18 KiB bank pair
  belongs to the projection branch. Attention uses no threadgroup array.
  Both helpers retain their barriers. No group depends on another.
* Poison owned output rectangles, place trailing canaries, then execute
  the assigned helper. Record seven salted owner words per group after
  reconvergence. Check the observed stream against the CPU map. In that
  **same dispatch** store both FP32 product tiles before their BF16 casts.
  Preserve precise sigmoid, BF16 multiplication and activation stores.
  Check every product word, final cast and positive FP32-only count,
  including partition totals across bands.
* Execute a second compact grid on identical inputs using the unchanged
  fused helper and compact destinations. This witness omits tag writes,
  poison, canaries and observer stores. Compare every BF16 output against
  the observed grid. Neither compact result is consumed by M. The FP32
  observations apply only to the observed variant.

## Evidence limits

The 258 ordered events cover 30,659 rows, 45 waves and 210,240 groups
per mixed variant. Counts below overlap where one check is a subset.

| Quantity | Compared words | Scope |
|---|---:|---|
| Live BF16 boundaries | 1,475,556,352 | Per arm versus U, indices 0,1,2,3,6,7,8 |
| Auxiliary BF16 projections | 1,067,423,744 | Gate and up after primary output, indices 4,5 |
| FP32 projections | 1,381,371,904 | Per arm versus U, includes separate O and down diagnostics |
| Live M gate/up FP32 | 802,160,640 | Subset of M's FP32 comparisons from the 45 observed grids |
| Compact attention BF16 | 117,652,480 | Against M, which also checks these against U |
| Compact activation BF16 | 401,080,320 | Against M |
| Coordinate trace FP32 | 397,797,120 | Separate direct versus computed last-tile coordinate diagnostic |

The final band's gate/up FP32 totals and the U and S totals use the
separate LongCapture evaluation. The coordinate trace does not observe
mixed attention's internal carries. The compact variant has no owner
tags. Coverage combines the source bijection, observed tags, finite
checks and bitwise comparisons. It cannot certify driver allocation
identity, arbitrary tensors, compiler resource limits, spill behavior,
latency, or simultaneous progress. The probe excludes QKV, RoPE, cache
mutation, chunk zero, layer 39, the last singleton and generation.

## Conditional handoff

The trusted supervisor supplies four independent (plan, terminal, outer
exit) tuples. Supply a separate pair (owner stream SHA-256, C++ exit)
for the host mapping. The required stream is
50450784a26191e88fe13487dbc3bd5f40c1571f4212176fa67ac9286792e343.

~~~python
stage.ancestors(root, short, serial8, serial32, mixed8, grid,
                verify_short, verify_serial, verify_mixed)
files = stage.compose(pin, short, serial8, serial32, mixed8, grid,
                      verify_short, verify_serial, verify_mixed,
                      read_pbench, root=root)
result = check.replay(raw, pin, events_sha256, child_exit, outer_exit, root=root)
~~~

Supply trusted replay functions for short(*slot), serial(n,*slot) and
mixed(n,*slot). All must have independently observed clean exits and
complete numerical passes. Both the 32K serial and 8K mixed records must
bind the same 8K serial pair and short predecessor. The 8K mixed record
must bind the C++ proof too. No external input is requested by compose
before these checks. Only the two original sourcem5fused headers can
complete the source map. Use the unchanged 22-object kit and verify
every artifact in the returned manifest before and after use.

Only a separately authorized supervisor could attempt a one-shot run.
It must enforce the common cutover identity, exclusive queue, M5 Pro
48 GiB, AC, no swap-outs, measured peak strictly below 12 GiB, 180 s
deadline and clean build and live guard exits. Use OS_MIXED_LONG_GATE=1
alone among the operator switches, with the three inherited queue and
power guards. Preserve any stopped or partial attempt. Replay at most
65,536 raw event bytes against their independent digest. A successful
numerical decision is synthetic_fused_adjacent_match. Timing, reader
and launch authority remain false in every result. Any later performance
test needs a separate design without this observer and must independently
validate its own executed path.
