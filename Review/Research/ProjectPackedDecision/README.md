# Where did the packed project reader gain or lose time?

This secondary analysis uses only sealed project-reader observations. It reconstructs the [published timing decision](../ProjectPathCheck/README.md) in integer nanoseconds, then separates the observed portions of A's first wait. It does not rerun the scorer or authorize a new profile.

~~~sh
D=Research/ProjectPackedDecision
python3 -I -B -S "$D/decision.py"
python3 -I -B -S "$D/test_decision.py"
~~~

Both public studies and their externally recorded registry digests are now selected by default. To replay a private copy of the second 32K attempt, supply the sealed directory and its registry SHA-256. The first and second attempts use the same plan. The checker binds the 14 direct and clean rows of the repeat independently, then requires all 18 registered records and the original verified report. It rejects incomplete folders. No tokenizer, native worktree or checkpoint is required. The original [stopped 32K attempt](../../docs/prefill/project-cycle2/OPERATIONS.md) remains excluded.

~~~sh
python3 -I -B -S "$D/decision.py" --long "$SEALED" --stamp "$STAMP"
python3 -I -B -S "$D/test_decision.py" --long "$SEALED" --stamp "$STAMP"
~~~

## What the clocks support

* Pair 0 is foreground only. Pairs 1–6 measure A with zero reuse before the chat trigger. Pairs 7–8 interrupt the prompt and never enter that mean. Keep the registered all-eight hit, intended-chat and completion rules. Intended chat wait includes sender lateness, pickup and service to first visible text.
* Each fresh interval runs from service start to first ID. Split it into startup until the first poll, 38 adjacent poll intervals per chunk, the 39-to-1 seams between chunks, final poll to prediction and prediction to first delivery. At revision 1b29abe the live reader evaluates KV planes and synchronizes before each poll. The first poll covers two cache layers. The seams include publication, setup and work in the next chunk. These wall intervals do not isolate individual kernels.
* The paired executable substitutes seven projection calls per full layer. It has no separate panel-layout conversion. First use remains charged wherever it occurred. The launcher-to-first-ID sensitivity also includes process startup and model loading. No separate timer isolates setup or compilation. Never add an inferred reorder cost, a microbenchmark saving or a different reader's timing.
* An equal hypothetical reduction in each packed A time must clear the 3% mean, five strict wins, both order totals and all single-pair omissions. The checker computes the smallest such reduction to the nanosecond. Other timing and correctness tests remain independently binding. The free-startup sensitivity sets even the real work through the first poll to zero on packed only.
* Report the wall gap and system swap-counter change between arms separately. Neither contributes to a service clock. The original guards apply inside each launch. For sensitivity, scale each packed A time by stock/packed time in the paired short chat service or subsequent B first-to-last-ID interval. Both paths use unchanged code and identical responses, but run later. They can still reflect interference, thermal state and earlier work. They cannot estimate a causal correction. Keep all rows and use the original outcome.
* The pinned report supplies original task scoring, timely decisions and sample estimates. The checker compares direct clocks, IDs, cache hashes, call totals, fallback and guard values, then cross-checks the registered decision. Each length is a repeated single project. Correctness of the preserved reply is separate from parity. A is wrong in the 32K control.

## 32K decision

**Keep the stock path.** The [completed repeat](../../docs/prefill/project-cycle2/evidence/p-packed-32704-02/verified.json) matched all 910 delivered predictions and 50 active state checks. The first agent answered incorrectly on both paths. Peak sampled memory was 10.949 GiB and none of the 18 launches recorded swap growth. One gap between trials spanned about 51 minutes and 188 system swap-out pages. No claim about the cause follows from the gap. Keep every registered pair.

The clean fresh mean went from 51.470 s to 49.941 s, a 2.971% reduction over six pairs with five wins. Running stock first gave 5.747% and running packed first gave 0.097%. A uniform further 14.917 ms would meet the 3% threshold for these first predictions alone. Across the eight loaded pairs the second agent waited 3.50% longer with a shared prefix, exceeding the 3% tolerance. The mean final output moved from 59.262 s to 59.637 s. Interrupting during prompt processing cost chat 105.49 ms on average over two pairs. Aggregate chat time masks this effect.

The within-chunk host intervals saved 1,614.70 ms. The time between chunks increased 52.73 ms and the final poll to prediction increased 33.64 ms. Including process launch reduces the first ID improvement to 2.64%. These intervals do not attribute savings to any single GPU operation. Do not combine them with gains against a different reader.

## 8K decision

Retain stock. A fell from 10.116 to 9.859 seconds, 2.54%, with four wins. Packed-first pairs lost 2.56%. Inside chunks A saved 321.50 ms, while the interval through the first poll increased 60.10 ms. Eliminating that entire interval in every packed process still leaves only four wins. An equal additional 391.41 ms per packed A would be needed to clear the first-wait tests. That exceeds the 46.70 ms shortfall to the mean criterion alone. Startup work cannot explain both losing pairs.

The end-to-start gaps in two packed-first pairs were 677 and 190 seconds. Scaling by B's unchanged decode or short chat service gives 4.88% or 6.92% savings, while measuring from process launch gives 0.95%. None replaces the measured 2.54%. The two interrupt pairs added 44.65 ms of intended chat delay on average, including 13.85 ms before pickup and 28.68 ms of additional service. Their separate result remains visible even though the all-eight chat rule passed.
