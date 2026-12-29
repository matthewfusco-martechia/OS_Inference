# Can later queries issue alongside earlier gate/up tiles?

**Hold the reader change.** The proposed job map is legal at the tensor dependency level. It offers a distinct way to ask whether projection tiles can fill idle time during attention softmax. At the rates observed when two large workloads shared this GPU, even choosing the best partition in hindsight misses 3% of each whole wait. Approaching the isolated arithmetic rates could make this a smaller optimization. It would still miss the 30% and 60% fresh-read targets.

Run from this checkout with Python 3.10+.

~~~sh
D=Research/ProjectRequestSchedule
python3 -I -B -S "$D/test_schedule.py" -v
python3 -I -B -S "$D/schedule.py" | cmp - "$D/report.json"
~~~

[The reference dispatcher](schedule.py) pins the public Swift and generator sources, [reader identities](../ProjectHistoryBudget/report.json) and [profile replay](../ProjectSpeedFrontier/frontier.py). The latter checks AC-02, the two prior dictionary GPU traces and their verified summaries, the arithmetic rates and dual-01. Only published aggregate evidence is needed. [Results](report.json) confer no launch authority.

## The boundary that must stay fixed

One request, no history from another turn. Preserve 4 × 2,048 or 16 × 2,044 rows minus the held last ID. A logical chunk sees packed, re-expanded earlier K/V and **unrounded current** K/V. Moving its start changes the operand, e.g. a live BF16 value of 1.25 versus 1 after unit-step affine4 quantization. Keep one full QKV, RoPE, cache append and conversion at the old pitch, then operate on disjoint query and projection rows. Keep chunk zero, layer 39, the last token and decode unchanged.

The [resident address calculation](../../scripts/first_read/m5_attention_next_source.py#L40) derives the diagonal from kL−qL. In chunk 1 of the long path, splitting at row 512 and merely shrinking qL to 512 moves the first query in band two from key limit 2,556 to 3,576 inclusive. Even clipping both lengths at a split would replace some real inputs in a partially masked 32-key slab. Keep the full lengths, strides, physical K/V and absolute 64-row group IDs. Apply a local offset **only to the output address** if allocating a disjoint result.

## One concrete schedule

* Four consecutive bands of 512 rows, masking only the very last 64-row tile as before. After first-band attention, run that band's entire O projection, residual and norm. Now its gate/up and the *next* band's attention have all their inputs. A single proposed Metal grid distributes independent threadgroups between these two outputs. Each group does one original job and has no dependence on another group's progress. End the dispatch before consuming either output. Complete activation if separate and the full down projection for the earlier band. Repeat for all three boundaries, finish the last band and rejoin rows before the next layer. [order()](schedule.py) models dependencies with no host waits.
* [jobs()](schedule.py) places 320 attention groups among 4,352 gate/up groups per wave. For 128-thread group i, a step in floor(i × 320 / 4,672) assigns the corresponding attention group. The others run the original four-row-tile projection swizzle. Both products on the [short path](../../scripts/first_read/M5Packed.swift#L20) remain separate, with 272 columns of 64 outputs each. The [long path](../../scripts/first_read/M5UnifiedFusion.swift) uses 544 paired groups of 32, with its original BF16 casts before activation. The branch is uniform over all 128 threads including every barrier. The mapping makes no promises about issue order or concurrent execution.
* Each owner still executes every FP32 K16 carry, causal K32 slab, rescaling and BF16 store in order. No split-K spill, coefficient approximation or reduction across owners. Four-tile stripe alignment is why cuts occur at multiples of 256 rows. Tests independently enumerate every legal adjacent triple and compare all owners to rectangles. They verify row dependencies, tails and seams. They cannot attest to arithmetic or compiler behavior.

Earlier [layer-wide batching](../../docs/prefill/stream/README.md) joined projection calls across chunks and lost 1.87% / 2.63%. [dual-01](../ProjectDualStream/README.md) used separate MLX streams across chunks and paired the entire FFN with conversion and attention. Its isolated savings were +0.67% / −0.67%. [Staggering](../ProjectStaggeredAttention/README.md) changed the softmax phase inside attention alone. Here disjoint query rows within *one* chunk allow interleaving independent jobs in *one* grid, without two Python or Swift graphs or a second cache owner.

## Conditional service model

| Quantity | 8,192 | 32,704 |
|---|---:|---:|
| [AC-02](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) mean first ID, original → current, s | 10.320 → 8.255 | 54.256 → 45.091 |
| Further cut from current for 30% / 60% vs original | 12.48% / 49.99% | 15.77% / 51.87% |
| Four-band paired share in separate instrumented profile, raw s / profile s | 2.998 / 8.647 | 22.692 / 44.965 |
| Combined windows, layers 0–38 | 351 | 1,755 |
| Required raw paired reduction for 3% current | 8.65% | 5.94% |
| Necessary useful TOP/s, free scheduling / 100 µs extra per window | 30.62 / 31.02 | 30.17 / 30.42 |
| dual-01 candidate useful TOP/s | 29.14 | 27.45 |
| Modeled whole saving at those rates | 1.38% | −1.75% |
| At separate class-hot rates / adding 100 µs | 4.78% / 4.38% | 6.14% / 5.75% |
| Perfectly independent branches, unchanged durations | 9.40% | 18.86% |

For each [stage-4 command](../../scripts/first_read/project_gpu.swift#L10) assign time proportional to issued 64×32 slabs. Stage 7 uses the share of padded 64-row tiles. The separate short activation stays charged. These two selected commands never overlap each other in the traces. Retain unselected work, fixed dispatch costs outside the pair and the original profile denominator. For two assigned durations A and G, model the mixed window as at least max(A, G, arithmetic time). Discount positive savings by the fraction exclusive of other commands. Charge any losses in full. Transfer the saved **fraction** to AC-02. Raw necessary rates and reductions use the more favorable undiscounted window and allow pooling across layers. GPU command clocks include stalls. No subcommand service, occupancy, transaction counts or independent issue rate was measured.

For the dual sensitivity, divide useful causal QK and PV plus both gate products by the earlier dual rate. That operator mix and clock differ. For the favorable hot sensitivity, sum tiled QK, PV and gate/up times at [32.93, 32.16 and 32.55 TOP/s](../ProjectArithmeticRates/README.md) respectively. These are repeated-panel proxies, excluding additional real unpack and softmax costs. Count two operations per multiply-add. For tile q numbered from zero, charge ceil((past + min(64(q+1), m))/32) slabs, 40 heads, dimensions 128 for each QK and PV. Charge 2 × 5,120 × 17,408 products per gate/up row. The 8K physical schedule is conditional on obtaining an inline match to the installed MLX implementation.

**Avoid fitting a band size to one trace.** Enumerate all 128 subsets of the seven legal cut points per chunk. Hold cuts across the 39 layers and pair only neighboring bands. Allow skipping an entire chunk. Even the best hindsight savings at the dual rate are 1.94% / 0.65%. At the favorable hot rates, granting full raw overlap credit, the best are 5.57% / 7.36%. Even granting two fully independent lanes at unchanged durations and full credit, this family reaches only 10.79% at 8K. These are model-specific limits, not silicon limits. No hindsight choice enters the four-band proposal.

## Investment decision and hard stops

The original Q and dense K/V must now outlive the first gate/up, up to 52.0 / 147.7 MiB of concurrent payload before aliasing, other outputs, compiler scratch or the allocator. The combined dispatch can impose 18 KiB threadgroup storage even on attention groups. The total number of logical weight-tile visits is unchanged. If each extra band forced a cold refill of O, gate, up and down once, the additional payload would be 58.0 / 289.8 GB. The remaining optimistic margin over 3% would require 376 / 205 GB/s of additional exposed refill service. Actual cache behavior is unknown. AC-02's 9.527 / 10.950 GiB sampled peaks cannot establish safety.

**Do not stage a full reader on this evidence.** A future proof would need an auditable inline 8K SDPA implementation and matching output layout. Calling [the resident converter](../../scripts/first_read/M5AttentionNext.swift#L143) on a shorter query is unsafe. The [prior 8K replacement](../../docs/prefill/metal-core/README.md) won one of two documents. Existing full-width guards reject the proposed band inputs. No guards were changed.

Reopen only for a credible single-grid implementation above both rate floors. First compare one complete four-band block to the unmodified full-width operator, with a serial four-band arm to charge the split itself. Use all history shapes and matched layer controls, reverse order, include layout, allocation, launch and completion, retain sequence, finite FP32 boundary words, all BF16 words, unchanged scratch and no residency or swap regression. Demand 3% whole projected saving in each order and length after **all** changed operations. Stop on any miss. Only later could a matched full-request run test that gain under 12 GiB with all 64 predictions, cache after prompt and decode, scores including the original 15/16 and 4/16, zero reuse and unchanged fallbacks. Reject unsupported shapes before mutation. Never rerun a touched cache on failure.
