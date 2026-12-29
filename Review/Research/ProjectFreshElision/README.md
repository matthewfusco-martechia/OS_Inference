# Can repeated rows remove enough fresh projection work?

**Stop before an engine trial.** Equal token IDs can certify a small first-layer saving. Even deleting every input and QKV command in that layer would account for at most 0.48% at 8K or 1.08% at 32K in the transferred timing model. Later layers need evidence of bit-identical activations. The archived traces contain no such counts.

The [prior layout screen](../../docs/prefill/project-cycle2/evidence/locality-01/verified.json) gave +2.67% / −1.02% at 8K and +3.05% / −0.43% at 32K in opposite orders. It kept all products. The [rank-seven](../ProjectNextProjection/README.md) and [post-scale](../ProjectExactCodes/README.md) alternatives changed rounded results. This proposal instead evaluates a row once and scatters its exact output to each identical input within a single chunk and layer.

## Where equality holds

* The [forward pass](../../scripts/first_read/M5Unified.swift) uses a row lookup and RMS normalization before Q, K and V. On a fixed profile identical IDs can share these first-layer products. Scatter before query/key normalization and position-dependent rotation. Keep every original position, causal mask, BF16 live K/V and packed cache write.
* Later checks must use the actual input to each operation. Check the 5,120 BF16 words going into QKV, the 5,120 going into O, the 5,120 post-normalization words for gate/up and the 17,408 going into down. Equal gate/up inputs can share the entire feed-forward calculation through down, scattering **before** adding each original residual. A separate check at down could find additional matches. No independent site gets credit twice.
* The demonstrator repeats token T in T,U,U,T. With zero logits and V values 1,−1,−1,1, the two repeated-token contexts are exactly 1 and 0. No floating-point approximation is needed. For a second example, two rows differ by just one BF16 step in one of 5,120 channels. They agree on eight sampled words. With a legal affine4 group (scale −1, bias 15), one nonzero dot product term changes the stored result from 0x3f80 to 0x3f81. Both values would pack to code 14 with the same metadata. Neither sampled equality nor equal packed values can replace full live equality. These are counterexamples to general shortcuts, without any assumption about checkpoint frequencies.
* Keep all 39 multirow blocks distinct. The cache-only last layer and the one held-out final token stay charged. The 8K and 32K paths issue 32 row tiles per projection per chunk. There are only 1 and 65 padded row slots in total per complete layer. Padding alone cannot remove a tile from any command. A row with frequency k saves at most k−1 evaluations.

## Required coverage

The checker uses the [paired AC-02 waits](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) and both earlier dictionary GPU traces. It transfers the selected command unions divided by profiled first-token time to current means of 8.255 and 45.091 s. The low estimate subtracts the unselected union from the whole union. The high estimate credits all selected intervals. Neither is a hardware limit. Assume selected times scale linearly with issued row tiles, with free checking, gathering, scatter, routing and fallback. Attention and other costs remain fixed. The first-layer and feed-forward scopes overlap the complete projection scope.

| Selected calls | Input | Modeled seconds | Uniform tiles removed per 32 for 3% / 30% / 60% |
|---|---:|---:|---:|
| QKV, O, gate/up, activation, down | 8,192 | 6.799–6.895 | 2 / 5 / 20 |
| Same | 32,704 | 27.112–27.692 | 2 / 9 / 28 |
| Gate/up through down | 8,192 | 5.525–5.599 | 2 / 6 / 24 |
| Same | 32,704 | 21.884–22.436 | 2 / 11 / impossible |

The 3% screen uses current time. The two larger goals use original time and need another 1.030 / 4.126 seconds at 8K and 7.112 / 23.389 seconds at 32K. The table assumes equal savings in every selected command. With ideal 64-row packing, five and nine removed tiles require at least 320 and 572 redundant live rows per full chunk for 30%. Each tail needs one fewer. The [packed wrapper](../../scripts/first_read/m5_more.py) and [fused gate/up](../../scripts/first_read/M5UnifiedFusion.swift) use four-tile stripes in local mode. Maintaining complete stripes raises the full-chunk requirements to 512 and 764 rows. The present wrappers reject compact heights. Both models would require new guarded dispatch.

## Smallest useful falsifier

On a future authorized diagnostic only, count distinct tuples of eight fixed unsigned BF16 words per input site, columns 1 + j × width/8 for j in 0…7. Retain only the count. Distinct tuples lower-bound the number of distinct full rows. Collisions make this rejection test more favorable to the idea. They can never authorize a merge. The four-site sample requests 20.4 / 81.6 MB of logical reads versus 20.9 / 83.6 GB for one full scan. These byte counts omit sorting and all output movement.

The function upper accepts the original trace rows plus exactly one (chunk, layer, stage, live rows, distinct count) per site. Stages 1, 5, 7, 9 follow [BalanceMeter](../../scripts/first_read/project_gpu.swift). It credits short activation to stage 7 and keeps long fusion inside stage 7. Each command gets at most 32 − ceil(distinct / 64) removable tiles in the ideal model. It sums duration-weighted credit and caps it at the union. Divide by profiled TTFT in nanoseconds. If every first-layer QKV chunk collapses to one representative but every other site has at least 1,921 distinct sampled tuples, even this favorable projection-only estimate is just **2.93% / 2.20%**. This is a synthetic threshold, not a measurement of actual activations.

Retire a length below 3% even with free overhead. Above it, require full word comparison with original order restored, exact K16 accumulation and BF16 epilogues, collision and unsupported-shape fallback before mutation, every active cache byte and forced ID, unchanged scores including failures, and paired whole-request improvements in both orders including every check and synchronization. If there is insufficient multiplicity, spend the next latency study on authorized repeat reads or foreground scheduling and keep those results separate from zero-reuse performance.

## Offline checks

~~~sh
D=Research/ProjectFreshElision
python3 -I -B -S "$D/test_elision.py" -v
python3 -I -B -S "$D/elision.py"
~~~

The script pins the four published trace and pair files, the AC and locality summaries, and seven source files. No model, prompt arrays, generated Metal headers, native libraries or device access are needed. JSON required_tiles lists 3%, 30%, then 60%, each as exclusive and inclusive estimates. A null value means the target exceeds the modeled removable work.
