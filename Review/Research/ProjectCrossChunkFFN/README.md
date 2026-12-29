# Could the same fresh document contain an exactly reusable feed-forward tile?

**Pause without a device trial.** No repeated contextual row was possible *within* the sampled chunks. The records cannot establish a single match *between* chunks. Even with free exact checking, hits on the costliest eligible tiles and no other overhead, this adjacent-chunk design would need at least 218 and 1,156 entire tiles for a 3% reduction of the current waits. A 64 MiB payload would miss that hurdle even with perfect coverage of its most valuable fixed slots.

## What the records actually say

The [diagnostic](../ProjectActivationCounts/ActivationCounts.swift.in) sampled eight unsigned BF16 words per input row at QKV, output, gate/up and down. The [sealed census](../../docs/prefill/project-cycle2/evidence/count-01/verified.json) retained each site's distinct count separately. One fresh, already seen G64 dictionary prompt at each length produced all 64 reference IDs. Dictionary scores remained 8/8 and 0/8. Preserving the latter failure confers no quality improvement.

Equal IDs certify identical layer-zero embedding and input normalization on these paths. Shared QKV results would need scattering **before** rotation and causal attention. The [first-layer bound](../ProjectFreshElision/README.md) gives 0.48% and 1.08% even if that entire input and QKV stage vanished. Context makes later positions differ. All other 620 and 2,480 sites had one unique tag per live row. This excludes even one identical complete row within each such site, hence any repeated sequence of those rows. Crediting the remaining layer-zero QKV possibilities at 64-row granularity gives at most 0.2514% and 0.2182% in the transferred model.

The new question concerns different chunks of the same request. The [prior prefix study](../ProjectFreshStrategy/README.md) tested partial input **channels** within a chunk. Neither that study nor the above counts measured intersections across chunks. The same two distinct counts can arise from identical aligned tags or entirely disjoint ones. Even cross-chunk matches of all sampled words at **both** FFN sites would only be a necessary condition.

## Strict proposal and counterexample

At [post-normalization](../../scripts/first_read/M5Unified.swift#L122), compare every one of the 64 × 5,120 BF16 words at an aligned, complete tile against the preceding chunk, for the same layer, positions within tile, shape, checkpoint, effective weights, kernel and profile. Keep only request-local entries. A hit can return the cached BF16 down result **before** adding the current residual. A miss runs unchanged. Recompute all attention, rotary and cache writes. An equal normalized row cannot stand in for the residual. Constant rows of 1 and 2 with unit gain and epsilon 1e-6 both normalize to BF16 1 but give different residual sums.

The sparse CPU example uses affine4 code 14 with scale −s and bias 15s to select coefficient s, and code 15 elsewhere to select zero. The gate selects 16 × 1 and its SiLU rounds to BF16 16. Up selects one unsampled and one sampled channel. Swap two adjacent finite BF16 words at unsampled post channels 2 and 3. Only unsampled activation channel 0 changes. Down selects it with coefficient 1/16. All 64 pairs retain identical tags at both sites while all 64 selected output words change. This demonstrates a failure of the statistic without assuming such weights occur in the model.

A future implementation would use a device-local, group-uniform hit mask indexed by **logical** block.y after the [packed](../../scripts/first_read/M5Packed.swift#L29) or [fused](../../scripts/first_read/M5UnifiedFusion.swift#L21) coordinate transform. Do not diverge around barriers. Define skipped outputs, e.g. zero-fill before the separate short activation, and supply the saved down result at the correct output row. Misses keep the entire K16 sequence and BF16 casts. Cache updates must follow all readers. Disable the path for nonfinite words, cancellation, stale metadata, partial tiles or unsupported shape before using cached values. Drop entries on termination. No alias across requests or layers. No such runtime is enabled here.

## How many hits would matter?

Prices use the [8K](../../docs/prefill/project-cycle/evidence/tail-8192/verified.json) and [32K](../../docs/prefill/project-cycle/evidence/tail-32704/verified.json) instrumented dictionary GPU command traces. The pinned loader verifies mutual non-overlap of the selected commands. Charge only stages 7 and 9, including fused long activation once. Short standalone activation stays charged. Give each hit 1/32 of its pair of command intervals, even if other work overlaps them. Transfer this fraction of instrumented first-token time to the [AC-02 current means](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json). The 3% planning hurdle uses current time. The 30% and 60% goals use the original AC control. No linear scaling assumption constitutes an actual timing or hardware limit.

| Quantity | 8,192 | 32,704 |
|---|---:|---:|
| Original / current mean seconds | 10.320 / 8.255 | 54.256 / 45.091 |
| Eligible adjacent pairs × 39 layers × full tiles | 2 × 39 × 32 | 14 × 39 × 31 |
| Full hits needed for 3%, free checks | 218 of 2,496 | 1,156 of 16,926 |
| Same with 1% extra total cost | 292 | 1,544 |
| Hits needed for 30% vs original | 921 | 6,141 |
| Maximum saving vs current at all hits | 33.19% | 42.31% |
| Saving required for 60% vs original | 49.99% | 51.87% |
| Full retained input and result payload | 1,560 MiB | 1,511.25 MiB |
| Best fixed-slot saving with 64 MiB | 1.40% | 1.81% |

The first chunk has no predecessor. The final multirow chunk has different geometry (2,047 or 2,043 live rows), so receives no credit. Exclude partial blocks, layer 39 and the held token. Sort tile costs most expensive first to minimize the necessary hit counts. A fixed slot at a layer and tile position can instead earn its summed cost across pairs. Each consumes 1.25 MiB of payload in this chunk-major design. Hypothetically adding a full table to the 32K sampled process peak of 10.95 GiB would cross 12 GiB. The additive stress scenario ranks fixed slots by hindsight until the next payload would reach that cap. It grants no capacity or scheduling authority. A sampled peak supplies no hard bound. Full comparison alone reads 3.27 / 22.19 GB of logical inputs, excluding update traffic, stored result reads, masking, synchronization and allocation. These figures do not measure DRAM traffic.

## Cheapest potential falsifier

Only if a future approved diagnostic already samples both streams, compare previous and current tags before disposal. Keep just the two preceding eight-word tags per position per layer for full tiles (2.44 / 2.36 MiB of payload). Use `tag_upper` to count complete tiles where both tags match at all 64 corresponding rows. Publish only ordered triples `[chunk,layer,count]` for chunks 1 through 2 or 14 and layers 0 through 38. `count_screen(n, charge, total, counts)` takes costs from `_, total, charge = costs(n, *archive())`. It can reject a length below 3%. It cannot grant reuse or authenticate a new trial. Activation tags are a retrospective check only because computing them in a live guard would already incur the gate and up products.

Higher coverage would still require exact word comparison, paid guards, both orders on matched AC whole requests, identical all-64 IDs, independently matched prompt and completed active bytes of all 240 planes, protected fallback, strict under-12 GiB and no swap-outs. The two previous [loader](../ProjectGateWork/README.md) and [scheduling](../ProjectOverlapCeiling/README.md) sensitivities also miss 3% at both lengths. No unseen document or other arithmetic profile is covered.

## Reproduce

Run from the repository root using only standard Python. The pinned [census helper](../ProjectFreshStrategy/prefix.py) checks the registered source, trace and public evidence hashes.

~~~sh
D=Research/ProjectCrossChunkFFN
python3 -I -B -S "$D/test_adjacent.py" -v
python3 -I -B -S "$D/adjacent.py" | cmp - "$D/report.json"
~~~
