# Can two score fragments share one maximum reduction?

**Keep the 32K resident kernel.** The guarded transformation preserves
the running maximum under the conditions below. Its potential saving
is confined to part of the maximum calculation. The existing timings
give no evidence of enough exposed time to justify a dispatch test.
This is a CPU study of the M5 Pro group-64 route for a fresh 32,704-ID
prompt. There are no shader, model or application changes.

## Exact scope

In the registered `sourcem5attnl/M5AttentionNextSource.swift`, lines
611–628 and 903–913 reduce each fragment. Line 1554 applies that operation
to a fully visible 32-key slab. The masked loop has a second call and
stays unchanged. The [generator](../../scripts/first_read/m5_attention_next_source.py#L64)
retains the ordered score and value products. The
[loop split](../../scripts/first_read/m5_core_stage.py#L115) determines
the common visibility limit. The [holdout plan](../../docs/prefill/metal-core/holdout/plan.json)
and [history report](../ProjectHistoryBudget/report.json) agree on the
generated file's SHA-256, `7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040`.
The portable study checks this identity against both records. An optional
local check verifies the generated file itself.

Each 32-lane SIMD group handles 16 query rows. Each lane contributes
four scores twice per row, once in each 16-key fragment, for two rows.
Keep the original pairwise maximum of each four scores. For one receiving
lane, let A and B be the four local maxima in each fragment, in the order
of lane XOR 0, 1, 8 and 9. Let R take pairwise maxima across XOR 1 then
XOR 8. Let p be the incoming maximum.

* The control takes `max(max(p, R(A)), R(B))`.
* The proposal takes `max(p, R(elementwise_max(A, B)))`.

On finite normal binary32 values, both select the largest of the same
nine numbers. Distinct normal words represent distinct values. Ties
therefore select identical bits and there is no arithmetic rounding in
this regrouping. This proof starts **after** the two unchanged local
maxima. It assumes ordinary max selection on normal operands. It proves
nothing about reordering the denominator, the FP32 multiply-accumulates,
or merging independently normalized partial outputs. The
[ordered-sum witness](../ProjectAttentionBudget/README.md#why-a-parallel-merge-is-unsafe)
still applies.

**Signed-zero failure.** With a left-biased tie, take p = −1,
A = (−1, −0, −1, −1) and B = (+0, −1, −1, −1). The control returns
`80000000` and unguarded regrouping returns `00000000`. Each local
maximum can come from four identical scores. This is a counterexample
to an unrestricted bit-identity argument, without assuming a particular
Metal tie rule or a changed final prediction.

### Guard for a future implementation

Limit eligibility to the first loop and complete groups of 16 live query
rows. Inspect the raw exponent bits of both local maxima and p for each
of the two rows in each lane. Only exponents 1–254 pass. Use one
SIMD-wide all vote over the six checks per lane. A zero of either sign,
subnormal, infinity or NaN in any checked field sends the **whole SIMD
group** to the original two reductions. Preserve the original four-score
trees and operand order on fallback. Reconverge before all existing
barriers. Keep the current score scale, exponential, denominator order,
output scaling, value updates, casts, live BF16 rows and cache unchanged.
Do not move a threadgroup barrier inside the branch.

The [CPU checks](test_maxima.py) cover lane orientation, all 19,683
assignments from a three-value normal grid, 1,344 exceptional-field
placements, exponent boundaries, the tie failure and adverse evidence
changes. They cannot certify compiler behavior, eligibility on real
activations, or the timing behavior of a data-dependent branch.

## What could be saved

The [report](report.json) reconstructs 405,500,160 fully visible
threadgroup visits over 15 chunks and 39 layers, leaving 2,193,360 edge
visits untouched. Excluding incomplete final SIMD groups leaves at most
1,608,603,360 eligible SIMD visits. Per lane per row, the two local trees
cost six maxima either way. Total maxima fall from 12 to 10 and scalar
shuffle expressions from four to two. At full eligibility this removes
205.90 billion expressions of each kind. It also tests 308.85 billion
exponents and adds 1.61 billion group votes. These are source counts.
Issued instructions, stalls and physical traffic are unknown.

The [previous budget](../ProjectAttentionBudget/report.json) and
[raw command trace](../../docs/prefill/project-cycle/evidence/tail-32704/records/dictionary-gpu-32704.metal.json)
agree on 15.981072 s of resident attention across 585 commands, or
15.632578 s exclusive. All 348.494 ms of overlap are between layer 38
attention and the next chunk's layer 0 input, at 14 boundaries. Command
intervals can include waits. The [six-buffer recorder](../../scripts/first_read/project_gpu_metal.cpp)
spent 14.048 host seconds opening these commands including throttling
and 29.302 ms submitting. Neither host duration is added to GPU time.
There were no per-dispatch or traffic samples.

Assume additive exposed costs proportional to each expression count,
no guard cost, full coverage and unchanged scheduling. Even if all
row-maximum time went to shuffles, this would remove at most half that
time. For a target saving of D seconds and resident cost R seconds, the
row-maximum path must account for at least 2D/R of resident time. The
whole-prompt rows transfer the earlier trace shares to the [AC-02 means](../../docs/prefill/project-cycle2/evidence/ac-02/summary.json).

| Objective | Required share of resident time in row maxima |
| --- | ---: |
| 10% less time for conversion plus attention | 20.34–20.35% |
| 3% less time for the current prompt | 16.88–17.26% |
| 30% less time than the original prompt | 88.76–90.74% |
| 60% less time than the original prompt | Impossible even with free resident attention |

By comparison, the entire gap to repeated-operand QK and PV helpers
accounts for 16.19–18.02% of modeled resident time. That gap includes
operand movement, **all** online dependencies and other differences.
It gives neither an isolated maximum cost nor a hardware limit.
The prior [panel, lookahead and adjacent experiments](../ProjectAttentionBudget/README.md)
targeted movement or scheduling. This proposal leaves those unchanged.

## Before any device trial

Require independent evidence that enough time is exposed in the maximum
path after guard and fallback costs. Review data-dependent execution
before considering sensitive inputs. Reject any source drift, assumption
of relaxed zero or NaN semantics, or change to the sum or products.
If that review passes, first compare all FP32 words after the maximum
and each online update against the original with normal, tied and
exceptional fixtures. Validate group-wide fallback and unchanged
barriers. Stop on a single difference. Only then consider the previous
[18-shape checks](../ProjectAdjacent/README.md) and the 10% combined
operator threshold before separate, paired full-document measurements.

## Replay

Use Python 3 standard library from the research root. Only the four
published inputs pinned in [maxima.py](maxima.py) are required.

~~~sh
R=Research/ProjectMaxima
python3 -I -B -S "$R/test_maxima.py"
python3 -I -B -S "$R/maxima.py" | cmp - "$R/report.json"
# Optional file identity check, changing only optional_header_checked
python3 -I -B -S "$R/maxima.py" --source "$PB/sourcem5attnl/M5AttentionNextSource.swift"
~~~
