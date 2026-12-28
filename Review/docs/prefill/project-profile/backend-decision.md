# First-read decision for a different matrix backend

**Stop tuning the existing single-SIMD-group helper for the 30% goal.**
Keep the installed 8K and 32K research routes as controls. One useful
decision remains before implementing a different backend. Can a Metal
tensor operation shared across four SIMD groups sustain enough exact work
to justify replacing both projections and attention?

## Required improvement

Run the following offline from the research checkout. The evidence directory
contains `tail-8192`, `tail-32704`, `hot-01` and `layout-01`.

```sh
python3 -I -B -S scripts/first_read/project_backend_budget.py "$EVIDENCE"
```

The targets use the [frozen original means](../scheduling/m5/summary.json)
of 9.046 and 48.849 seconds on battery. The AC dictionary controls took
8.395 and 46.975 seconds. These are planning comparisons across power
conditions and documents. A claim requires new paired original controls.

| Input | Goal | Target | Gap from AC | Projections alone | Attention alone | Both | Both, useful TOP/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | 30% | 6.332 s | 2.063 s | 1.43–1.44× | impossible | 1.349–1.355× | 40.22–40.90 |
| 32K | 30% | 34.194 s | 12.781 s | 1.80–1.83× | 4.19–4.51× | 1.389–1.401× | 38.65–39.82 |
| 8K | 60% | 3.618 s | 4.777 s | 3.26–3.37× | impossible | 2.493–2.540× | 74.35–76.68 |
| 32K | 60% | 19.539 s | 27.436 s | 20.42–34.94× | impossible | 2.508–2.592× | 69.77–73.69 |

Each multiple scales the [measured command interval union](throughput.md)
for that group while holding everything else fixed. The two ends allocate
shared intervals to accelerated work or to fixed work. An impossible cell
means the fixed cost exceeds the target. The large 32K projection-only
range follows from a residual budget of just 0.81–1.41 seconds.

The fastest [resident-operand median](hot-tensor.md) was 32.93 useful TOP/s
on a long QK proxy without the softmax recurrence. Assigning that rate
to **all** 238 or 1,270 trillion useful operations, with everything else
free, still gives 7.22 and 38.56 seconds. This is a sensitivity estimate.
It establishes no hardware limit. The K/V panel probe cut summed 32K
shape medians from 400.17 to 391.09 ms. Even a linear extrapolation over
39 layers saves 0.35 seconds of the 12.78-second gap. The probe clock
also includes stream completion. [Wider projections](../stream/README.md)
lost both lengths and [CPU splits](../balance/README.md) failed exactness.

## One proposed experiment, conditional on SDK support

The [pinned NAX helper](../../../scripts/first_read/project_hot_stage.py)
uses a 16 × 32 × 16 multiply-accumulate inside one SIMD group. Four groups
independently read the right operand for four row slices. The previous
experiment kept the destination alive within each group. Instead, test a
single native collective owning all 64 rows of the threadgroup and one
common right operand per step. Use 64 columns for packed projections,
32 for QK and four 32-column panels for PV. Give the tensor implementation
ownership of operand distribution. Keep K steps of 16 in ascending order,
BF16 inputs, FP32 destinations and the original FP32 left operand for PV.
This tests a different execution scope across both high-cost operations.
The SDK may lack the required descriptor or lower it to the same work.

1. **Reject early.** Require direct support for the collective, operand
   types, transposes and K order. Reject any inferred lane mapping, hidden
   precision change or unsupported shape. Compare one fixed implementation
   against the installed helper on the six existing dyadic and mixed
   fixtures. Fail on any FP32 word difference, unfilled lane or nonfinite
   value. Measure eight reversed pairs using completed Metal timestamps.
2. **Apply the arithmetic gate.** For each length use `proxy_weights` from
   the replay. Divide total work by the sum of each class's work divided
   by its candidate median rate. Require at least `gate_tops` (40.90 at
   8K and 39.82 at 32K, rounded) and at least six wins of eight on each
   weighted shape. The best prior weighted rates were only 28.80 and
   29.65. Retire a failing length. These long proxies omit real
   unpacking, online softmax and edge handling. Passing only justifies a
   representative operator test.
3. **Preserve the engine contract.** Only then test the complete packed
   projections, fused activation where installed, and causal 64-query,
   32-key blocks with unchanged mask, softmax order, live BF16 and packed
   history boundaries. Include all real row counts and seam cases. Reject
   any BF16 difference. Reject an unsupported request before a cache write
   and use the unchanged installed route with its original MLX fallback.
   A failure after a write discards the private state and fails the trial.
4. **Require the whole request.** Independently at each length, run the
   frozen original, current and candidate on the four matched fresh
   prompts in balanced order. Require every predicted ID and audited
   active cache digest to match, unchanged answer scores, zero reuse and
   swap-outs, sampled peak below 12 GiB, four wins against current and
   at least 30% lower mean latency against the paired original. Track 60%
   separately. Failure ends this experiment without modifying defaults.

This proposal includes no runtime or kernel changes. Neither collective
support nor any speedup has been demonstrated.
