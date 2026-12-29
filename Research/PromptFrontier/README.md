# Can a seven-wave, four-role prompt block change the first-ID decision?

**Stop before a new device job.** Even with hindsight and independent
attention progress, a single projection resource at unchanged service
times has **zero** scheduling slack beyond the reviewed two-job pattern
in all 117 short history blocks. In the most favorable hot-helper scenario
the best new ordering adds only 0.95% / 1.16% of the current whole wait
over that pattern. These results guide investment. The new and earlier
mixed schedules have no measured performance here.

Run these commands with Python 3.11 or newer from the repository root.

~~~sh
python3 -I -B -S Research/PromptFrontier/test_frontier.py -v
python3 -I -B -S Research/PromptFrontier/frontier.py | shasum -a 256
python3 -I -B -S Research/PromptFrontier/frontier.py
~~~

Expected report hash is
9fcc3c7e13193490b81949d72cd8d82b72a924e76fb0b08c4d317ac72e7efcb9.
The tool verifies [BlockCost](../../Research/BlockCost/plan.py)
and [ArchitectureBudget](../../Research/ArchitectureBudget/decision.py)
by digest before invoking their offline readers. Their pinned public inputs
include all four [AC-02](../../Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json)
pairs per length, the two dictionary command timelines, operator summaries
and existing source identities. No kit, model, current job or SDK is read.

## What changes

Keep all 39 bulk layers, the six cache planes, RoPE, QKV and history
conversion at each original chunk boundary. Keep chunk zero, layer 39,
the last ID and the decoder unchanged. Take four consecutive bands of 512
rows with the last clipped to the actual extent. For one band, the jobs are
attention A, output projection O, gate/up G and down D, in order. The
residual and normalization between O and G, separate short activation and
last residual stay charged and require completed predecessors. Long G
includes its original activation. Each projection requires all its K
inputs in the original order. No partial sums pass between owners.

The [current proposal](../../Research/ReaderWave/Layer.swift.in)
mixes only G and the following A, with O and D separate. A different
diagonal dispatch would take one band from **each** ready role. Its seven
grids are A0, A1/O0, A2/O1/G0, A3/O2/G1/D0, O3/G2/D1, G3/D2, D3.
Join between grids. Groups never wait on another group of their own grid.
Keep full absolute Q and live K/V lengths, causal mask, K32 slab sequence,
K16 FP32 carries, BF16 stores and compact versus diagnostic comparisons.
Never alias a live output with a pending input. Packing or tapping additional
roles in one Metal interface is unverified. The four-way wave alone requests
18 array inputs before metadata. Mixed tail projections would need new
ownership checks. The conservative alternative forces any clipped O/G/D
to run alone.

This differs from the earlier cross-chunk [two-stream launch](../../Review/Research/ProjectDualStream/README.md),
[nonmatrix lane](../../Review/Research/ProjectOverlapCeiling/README.md)
and [split-K activation producer](../../Review/Research/ProjectBlockBudget/README.md).
There is one original append per layer and chunk, no new inter-layer overlap,
no reordering of decoded history and no assumption of an equivalent CPU.

## What is excluded

| Seconds, prepared first ID | 8,192 | 32,704 |
|---|---:|---:|
| Observed mean original → current | 10.320 → 8.255 | 54.256 → 45.091 |
| Still required for 30% / 60% off original | 1.030 / 4.126 | 7.112 / 23.389 |
| Maximum saving if even chunk zero overlaps with free pipeline startup and flush | 3.428 | 21.252 |
| Remaining deficit to 60% under that relaxation | 0.699 | 2.137 |
| Maximum history-only saving with 32 independently scheduled row tiles | 2.700 | 19.958 |
| Same with all projections on one lane | 0.968 | 14.711 |

These are conditional ceilings for the selected stages at their existing
rates. Each chunk/layer still needs at least its longest single role,
even with infinite overlap among distinct roles. Remove those joins as
well and the minimum becomes the longest accumulated role. This still
excludes 60% at 8K. At 32K the saving ceiling rises to 24.645 s, so the
relaxed test alone cannot exclude the target there. Eliminating these
joins would require a different source and cache-lifetime argument.

The finer bound allows asynchronous 64-row releases and unrestricted
buffers. Charge A tiles by their actual counts of issued 32-key slabs
in the proposed geometry. The three projection stages each have constant
padded service per tile. Sorting A shortest first makes every kth release
as early as possible. Downstream jobs have identical service, so changing
their order cannot improve their finish counts. For projection times P
per tile, total chain C and slowest role B, completion is
max over k of sum(A through k) + C + (tiles−k)×B. Increasing A makes
this convex in k, so only the two endpoints matter. One projection lane
sets B=C. This reasoning relies on linear per-tile service. The coarser
longest-role ceiling does not.

## What would justify reopening

Search states count completed bands per role. A transition advances at most
one band per role, and its inputs must exist before that transition. The 70
states and 251 transitions cover **732,963** chronological calendars, or
309,500 with solo clipped projections. The minimum is chosen separately
for every measured chunk and layer. A real scheduler cannot know those
timings. If each later A fits beneath the preceding G, ReaderWave already
achieves A0 plus all projection service on the shared projection lane.
That condition holds in 117/117 and 234/585 blocks. At 32K the remaining
351 blocks could exploit more concurrency if the hardware sustains it.

| Conditional comparison | 8K | 32K |
|---|---:|---:|
| Seven-wave mixed grids, trillion issued operations | 149.93 | 975.46 |
| Aggregate service required for 3% of current, issued TOP/s | 31.97 | 31.36 |
| Required for 30% off original, issued TOP/s | 38.52 | 39.60 |
| Best saving using prior dual useful rate, exclusive to inclusive s | 0.028–0.086 | −0.625–0.324 |
| Seven-wave saving at per-class hot proxies, exclusive s | 0.294 | 2.187 |
| Increment over earlier calendar under those proxies, s | 0.070 | 0.221 |
| Exposed time per eliminated matrix call needed for 3% incremental credit | 217 µs | 322 µs |

Device-command overlap is counted once. The lower coverage counts only
intervals exclusive to the selected jobs, the upper all intervals with them.
Normalize the command durations to AC-02 once, preserving the remaining
wait. These measurements include unrelated stalls and the two instrumented
dictionary sessions changed their own clean waits by +3.0% / −4.3%.
The older dual-stream proxy uses useful operations and the recorded
29.14 / 27.45 useful TOP/s on different work. The hot case charges padded
products at the fastest isolated per-class BF16 rates, granting free
unpacking, softmax and packing. Each grid costs at least its lane floor.
Only mixed grids face the proxy, with unmixed work at existing service.
The rate thresholds solve the sum of these maxima for one common mixed
rate under exclusive coverage. They are service requirements, not chip
limits. The two proxy rates cannot be directly compared.

The diagonal's largest modeled disjoint payload including pending residuals
is 118 / 84 MiB and about 206 / 172 MiB with one wave's projection taps.
This excludes original QKV, K/V, model, views, retained diagnostics, kernel
scratch and driver overhead. Peak observations of 9.527 / 10.950 GiB
cannot admit it. The extra hidden join alone reads and writes 4.91 /
24.49 GB logically. At an assumed 200 GB/s fully exposed, the favorable
3% margin pays only 12.47 / 93.61 µs per extra graph operation, counting
repeated residuals, norms, short activation and join. Graph operations are
not necessarily physical kernels. No bandwidth or overlap was measured.

**First discriminator.** Use the earlier full, serial and two-role mixed
comparisons before adding an interface. Require demonstrated headroom in
both orders on complete blocks including all joins, warmup separately
charged, and real release of projection work while a different role runs.
A gain from attention hiding alone gives no evidence for faster simultaneous
O/G/D at 8K. Reopen this branch only if mixed service or measured exposed
launch costs support the additional gain. Require all ordinary and tapped
results, 64 IDs, both cache roots, each task score including failures,
zero reuse, no swap, independent headroom and sub-12-GiB process peaks.
Retain the unchanged reader before any mutation. Defer on unsafe capacity.
Drain and discard after a touched failure. No dispatch or benchmark is
enabled. The 60% objective needs a real rate or work change.
