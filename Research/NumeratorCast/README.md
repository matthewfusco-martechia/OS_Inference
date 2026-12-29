# Could rounding the partial attention sum change the next prediction?

The two K32 comparisons below give different answers at the same length after the same recent tokens. They leave a specific arithmetic question open. Does rounding the unnormalized attention numerator between the two native passes change a greedy prediction on the same input state?

Run from `Research/NumeratorCast` in the repository. Python 3.10+ and its standard library suffice.

~~~sh
python3 -I -B -S check.py
python3 -I -B -S test_check.py -v
~~~

The reader verifies public SHA-256 pins on five study indexes, the selected files within them and the relevant source. It calls the pinned ValuePhases baseline and ChoiceMargin checks. It rechecks the order mapping, recorded positional scores, stream digests, first stop, complete 64-ID identity and observer off/on state and rank evidence. The K32 responses admit an independent exact numeric grammar check. For G64 it checks digit runs and the cap, relying on the published classification for the surrounding labels. The original grades stand. No tokenizer, model, raw question or launch is needed.

## Recorded decisions

One logbook supplied three previously scored permutations. G64 got 12/24 positional fields and 0/3 strict stopped answers. All three G64 runs reached the cap. K32/V64 got 21/24 and 1/3. Sham got 6/8, original 7/8 and exchange 8/8. The three orders share a document. Repeated observers add no examples.

| Zero-based prediction | First error | Correct contrast | Two raw signed margins | Identical recent generated IDs | Different question + history IDs |
|---|---|---|---|---|---|
| 42 | Sham substitutes Elm for Birch | Original | −4.5 and +13.25 for 2 minus 7 | 9 | 2 + 10 |
| 48 | Original stops before Elm | Exchange | −3.375 and +30.75 for space minus stop | 35 | 2 + 6 |

Both pairs have correct free histories through the preceding ID. The first pair also has identical multisets of preceding answer tokens. The histories differ in each pair. Sham at 48 already follows a wrong digit and cannot identify an isolated stopping error. Forced IDs after a stop earn zero credit. The mixed value-width and supplied-history diagnostics cannot stand in for either comparison.

## Boundary and exclusions

Review/Sources/OscillaEngine/Metal/LongContext.hpp lines 102–143 store each GQA5 block's FP32 numerator as BF16. The common merge in Review/Sources/OscillaKernels/Metal/Attention.metal.swift lines 226–305 reads those values, with FP32 denominator and maximum. The K32 unpack specialization preserves the boundary. Wider stored values, changing cache writes, swapping in BF16 history or changing query scaling address other operations. Successful orders already pass this boundary, ruling out inevitable loss at a particular length.

The published original and sham stock witnesses record 256 partitions. This geometry for exchange is a source-based extrapolation. At prediction k the native call has 32,704 + k active rows. A changed token at t belongs to t modulo 256. All 12 or 8 changed positions are the last visit of separate full 128-row partitions. No changed pair collides in the first pass. In each contrast one question and one history position share a modulo-32 reduction group in the second pass. This coincidence has no demonstrated effect. With deterministic, context-independent first-layer projections and identical current input, at least 244 or 248 first-layer blocks have unchanged operands. This bound expires as soon as the running hidden state depends on the context. No hardware partial sums were recorded.

The current-row and scale trials stopped on load and the K16 trial on resources. Those treatments have no eligible result here. No pending study is scored as a negative.

## Synthetic falsifier

One coordinate uses zero scores, uniform attention and exactly representable affine4 groups. A nonzero extremum v uses offset v, step −v/15 and code 0. The other 63 zeros use code 15. A historical 15/16 and its negative cancel. A second block carries −ε/2 where ε = 15/16384. Assigning ε to one swapped row sums it with 15/16, which rounds back to 15/16. Assigning it to the other keeps it. The rounded outputs have opposite signs. Retaining FP32 through the merge gives identical positive BF16 outputs. This demonstrates a possible artifact with exact stored values. It supplies no estimate of logit impact.

## Single prospective test

Use only the three fixed K32/V64 questions. Run three stock controls first and then three same-build observational repeats, if separately authorized. Require every archived ID including audit tails, both active snapshots, recorded greedy choices and observer parity. Stop and retain any failed or unverified control. Preserve the existing safety gates, including the 2,560 MiB KV budget with reserve, process peak below 12 GiB and zero swap-outs.

On each repeat inspect only native calls 41 and 47, which consume the preceding ID to predict 42 and 48. Fork before the current row is appended from the identical, verified K32 state and consumed token. Prove ordinary replay of this branch first. Use private, disjoint writable current rows and scratch. Preserve the entire original stream and active state. Never feed a branch result back. Inject no target, history or grammar. Refuse a missing input-state or isolation proof.

Retain the FP32 partials before the normal cast and read them with the same second-pass arithmetic, including the final BF16 cast. Keep visits, query scale, unpack, sum, maxima and normalization identical. At the first divergence require equal incoming operands, pre-cast accumulators and normalization data and an actual changed post-merge BF16 word. Count later changes separately. A 40 × 256 × 128 FP32 scratch plane is 5 MiB, reusable across layers. A separate 512-row K32 writable tail would add 23.75 MiB. Charge actual backing and lifetime peaks including other scratch.

No changed merged word rules out this immediate path on the observed step. A changed word with the same wrong winner rules out this one-step repair. A changed winner with verified first divergence establishes local sensitivity to this boundary on that cache. Preserve all adverse switches, including the exchange control. The test cannot attribute a miss to content, establish free continuation after an alternative, prove full-task recovery or qualify a release.
