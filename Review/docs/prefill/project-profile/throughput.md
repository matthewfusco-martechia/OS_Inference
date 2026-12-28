# Throughput required for a fresh first read

Run this from the research checkout with `EVIDENCE` set to the parent of
the two verified `tail-8192` and `tail-32704` directories. The replay
checks both registrations, command trace hashes, clean controls and
summaries before using the intervals.

```sh
python3 -I -B -S scripts/first_read/project_throughput_test.py
python3 -I -B -S scripts/first_read/project_throughput.py "$EVIDENCE"
```

## Work counted

Let (M) be prompt length minus one. The measured multi-row portion
covers layers 0 through 38. Each layer has two 5,120 × 5,120 projections,
two 5,120 × 1,024 projections and three products with 5,120 × 17,408
weights. Count one multiplication and one addition for each weight and
active row. A causal query at zero-based position (i) has (i+1)
visible keys. Each of 40 heads uses 128 terms to score each key and
updates 128 output channels per probability. The script sums each actual
chunk, then checks the result against the full triangular pair count.

This convention counts useful arithmetic. Padding, future positions,
unpacking, softmax, activation, normalization, cache maintenance, the
cache-only layer and the last input token earn no additional operations.
Their time remains in the request. In particular, the long gate/up
command includes its fused activation. Rates count logical operations
per second. They do not measure hardware throughput limits, utilization,
physical memory transfers or bandwidth.

## Sensitivity

Divide work by the target time for the optimistic whole-request minimum.
For a conditional bound, merge overlapping GPU intervals first. One
scenario assigns the selected commands their entire interval union.
The other subtracts the union of all other commands from total coverage,
so shared intervals stay fixed. Scale these selected durations by clean
TTFT divided by profiled TTFT. Hold the rest fixed. If the fixed part
alone exceeds the target, no finite selected-stage speedup can reach it.
Otherwise divide selected duration by the remaining budget to get the
required speedup.

The script also reports nearest-rank percentiles across all 39 layers.
Every layer includes all chunks. Those within-run rates describe one
trial and cannot quantify run-to-run variability. The earlier targets
use 40% of the frozen battery baseline. The current AC trials provide
planning measurements under different conditions.

## Next experiment

The NAX helper already calls Metal cooperative tensor multiplication.
Test whether retaining the FP32 destination cooperative tensor across
16-wide reduction steps increases throughput, comparing against the
original fragment helper. First use resident inputs to isolate arithmetic
and preserve the K order. Then require agreement on actual packed
projections and full causal attention before considering an integrated
variant. A hot synthetic rate cannot establish the rate of the full
application. A low result is evidence about that implementation, without
establishing a hardware ceiling.
