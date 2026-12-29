# Can a better 4-bit key fit repair the last field?

**Keep the current controls.** The next test [compares native and MLX operands](../ProjectFitOperand/README.md) on synthetic data. The [offline results](report.json) provide no measured model gain, new speed result or release qualification. The proposed fit could be applied to every multirow key write of one fresh profile without inspecting a prompt, an answer or a token ID.

## What must improve

The pinned [ordering](../../docs/prefill/project-cycle2/evidence/order-01/verified.json) controls and [raw BF16 logit contrasts](../../docs/prefill/project-cycle2/evidence/choice-01/verified.json) describe three versions of **one** seen logbook. Indices start at zero.

| K32 control | Correct positions | First failure | Screen requirement |
| --- | ---: | --- | --- |
| Sham order | 6/8 | At 42 Elm's first digit leads Birch's by 4.50. Elm appears in the wrong slot. | Preserve the first 42 IDs and deliver both missing positions. |
| Second dictionary | 8/8 | None under K32. Full BF16 lost Maple and Elm. | Preserve all IDs through the stop. |
| Original order | 7/8 | At 48 stop leads space by 3.375 after seven correct fields. | Preserve the first 48 IDs and recover the final field. |
| Exchange | 8/8 | None. Space leads the ordinary stop by 30.75 at 48. | Preserve all IDs through the stop. |

Sham's stop follows a wrong prefix. Correcting that stop alone cannot repair Birch. The separate [final-key study](../../docs/prefill/project-cycle2/evidence/early-02/verified.json) changed no prediction on sham, despite a changed final cache. No other order ran in that study. The evidence does not isolate a cause.

Across the eight public 32K questions, [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/verified.json) scored 47/48 positions and 7/8 exact. Full BF16 scored 46/48 and 7/8 with a 14.24 GiB sample. Grade only the prefix before the first 151643 or 151645. Preserve all 64 predictions as an audit including the forced tail. A separate natural process verified the through-stop prefix for project A, B and short private chat in each width. The four screen questions do not have that separate evidence.

## Offline reproduction

Use Python 3.10+ at the review root. The source dependencies are ProjectG32Metal probe.py and stage.py, ProjectPrecisionJoin and ProjectPrecisionCrossover with their published evidence. All nonlocal helpers are hash checked. There are no model, tokenizer or device dependencies.

~~~sh
python3 -I -B -S Research/ProjectRecoveryCriteria/fit.py
python3 -I -B -S Research/ProjectRecoveryCriteria/criteria.py
python3 -I -B -S Research/ProjectRecoveryCriteria/test_criteria.py -v
~~~

The [scalar fit](fit.py) takes 32 post-RoPE BF16 keys and **existing** MLX affine4 fields. Four little-endian UInt32 words store 32 codes, low nibble first. One BF16 scale and bias apply per group. Keep all nibbles, range decisions and value quantization fixed for the *same input vector*. Fit the line x ≈ a q + b to actual input x and fixed digit q. The slope is (32 Σqx − Σq Σx) / (32 Σq² − (Σq)²). Then b = (Σx − a Σq)/32. Use the specified FP32 reduction tree and nearest-even BF16 storage. Reject corrupt inputs. Keep original bits for unsupported ranges, degenerate groups, sign reversal, coefficient ties or any failure of strict error reduction.

The native decoder widens the BF16 fields and computes q × scale + bias in FP32. MLX prefill produces BF16. Compare both one final rounding and rounding the product before adding bias. The public source alone cannot establish which intermediate rounding the compiled path uses. Require a strict reduction in squared error on all three paths. The CPU uses independent binary64 sums to audit FP32 decisions. Hold a physical test on any arithmetic disagreement. No software oracle proves behavior on the device.

Of 160 synthetic groups, 98 pass, 12 are degenerate, 21 retain the same coefficients and 29 fail strict improvement. Aggregate squared error falls 5.88% on native reconstruction and 5.96% or 6.17% on BF16 prefill. **All 98 accepted groups also worsen at least one coordinate on every path.** A unit query selecting channel 0 of fixture 7 raises absolute dot error from 0.001953125 to 0.015625. This counterexample rules out an attention or quality guarantee. The two BF16 orders differ on 129 groups. Artificial group counts are not model frequencies.

## Conditional low-cost screen

1. First exercise a disposable synthetic harness against the real dtype, affine packer, actual MLX historical read and native unpack. Include both native generic and grouped readers. For each reader, fit.py's verify_operands accepts measured fixture 7 receipts in off, shadow, fit order as defined by fixture_receipt. Channel 1 in the original prefill is 0.412109375 or 0.40625. Abort on an ambiguous or inconsistent result. Include saturated codes, constants, guard bytes, edge positions and invalid dtype and finite checks. Do not substitute the oracle's own numbers for measured receipts.
2. Only after that, use one separately pinned, single-turn binary based on the [ordinary K32 writer](../ProjectSelective/stage.py). Off keeps the original write. Shadow evaluates the fit and writes the original bits. Fit changes only K scales and biases for rows 0 through 32,702. Consume existing codes and input per chunk before it is released. Preserve current-chunk BF16 attention, positions, values, last singleton, decode writes, logits, argmax and feedback. No persistent reuse or mixing profiles. Later states and codes can legitimately differ after a changed read. Verify invariance against stock quantization of the identical input at each write.
3. Use the table order with three **fresh** processes per question, off then shadow then fit. Stop at the first unsuccessful process or triplet. Initial maximum is three 32K sham processes, roughly three minutes of prior process time before new overhead. Maximum twelve after review. Each needs an externally pinned plan and executable, all original input and checkpoint hashes, one-use attempts, power and launch guards, no swap-outs, genuine callback and 64-ID evidence, full primary replay and every visibility, foreign-marker and score check. No forced answers, grammar, supplied history, retries or answer-conditioned branching. Keep the original wrong control. Retain every started failure and unattempted index.
4. Require all archived IDs and 240 logical planes at prompt and final state to agree between off and shadow. Recheck prompt integrity. Match the independent choice study's roots where observed. The dictionary has only prediction anchors, so it requires its own two same-build state audits. For fit, require actual operand differences on both readers against the stock reconstruction of the same vector. Require the original scorer plus raw positioned, present-anywhere and format checks. Accept only eight exact six-digit fields followed by the original stop at 55. Reject any lost field, missed boundary or unapproved prompt.
5. The additional gate in [criteria.py](criteria.py) takes an ordered prefix of authenticated, already replayed row dictionaries via gate(rows). The synthetic fake() in [test_criteria.py](test_criteria.py) illustrates normalized fields. Use validate for per-row checks. Never pass summaries alone. The gate checks the ordinary K32 route and all three read modes, active roots, process counters, clocks, sample bounds and semantic holds. It cannot authenticate a new build, observe hardware, re-run a tokenizer or replace the primary replay. A complete result permits only a separate review. No model trial is registered here.

## Cost and remaining vetoes

A separate coefficient pass touches 41,859,840 groups in 640 layer/chunk writes. Reading 64 B of input, 16 B of codes and 4 B of metadata and writing 4 B costs 3.43 GiB of logical transfers. A single 2,044-row metadata output is 261,632 B. Retaining all outputs would add 159.68 MiB and retaining all inputs could hold another 2.50 GiB. Measure backing allocation, view lifetimes and high water. The unchanged cache is 1,567.5 MiB and the 2,560-row chat reserve adds 118.75 MiB within the 2,560 MiB KV cap. That cap excludes graph scratch. Hold on any process or sampled size at least 12 GiB.

The earlier K32 comparison won 3/8 long first-ID and forced-completion pairs. Its one 8K pair was 10.71% and 8.84% slower. A timing screen needs separate uninstrumented same-profile repeats, both orders, both sizes, per-request clocks and omissions, preserving independent G64 and K32 baselines and all native metrics. Reproduce original profiles unchanged off scope. Require zero lost correctness on every previously scored task and fresh, loaded, cancellation and reuse checks before considering service. Neither these CPU checks nor a four-case pass override the [existing decisions](../ProjectOutcomes/RETRIEVAL.md) or authorize confirmation inputs.
