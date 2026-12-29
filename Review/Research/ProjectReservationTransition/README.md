# Recheck the actual reservation before allocating

This CPU exercise addresses a specific gap between the [one-shot cache experiment](../ProjectTightCache/README.md) and a possible smaller quota. A rejected tight claim currently selects the valid stock allocation and reports the bypass **after allocation**. This is appropriate for that comparison. A caller with only enough space for the tight version must refuse the larger request before it starts.

## Run the arithmetic and ownership tests

From the review root, with Python 3.10+ and a C++17 compiler, run

~~~sh
python3 -I -B -S Research/ProjectReservationTransition/check.py
~~~

For split trees append `--engine /absolute/path/to/Sources/OscillaEngine`. The checker pins the dependencies, builds only the CPU test and budget code in a disposable directory here, and compares both native rows with the frozen [geometry](../ProjectTightCache/geometry.py). Expected output includes 2,531 successful assertions, simulated=true and authority=false. No model, GPU, device lock or external dependencies are used.

## Simultaneous KV, including a protected private chat

All values below are MiB (1,048,576 bytes). The G64 row costs 46,080 bytes across 40 layers. The fixed foreground reserve is 2,560 rows, or 112.5 MiB. Every column includes that reserve exactly once. Every prompt asks for 64 predictions. The continuation appends 512 prompt IDs including the previous reply.

| Initial prompt | Stock first request | Tight first request | After growth | Atomic replacement or growth | Exclusive single-layer growth |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 540 | 495 | 562.5 | 945 | 572.0625 |
| 32,704 | 1,597.5 | 1,552.5 | 1,620 | 3,060 | 1,656 |

At a quota of exactly 1,552.5 MiB, falling back from the 32K tight pitch to stock exceeds the limit by 47,185,920 bytes. At the ordinary 2,560 MiB cap the full replacement exceeds it by 500 MiB even though the resulting state would fit. Starting on stock and extending in place would keep the original 1,597.5 MiB for this example. The experiment checks for in-place eligibility separately. It never assumes the end-state size is the transition peak.

For a 40-layer growth from O old bytes to N larger new bytes, staging layer i from 0 to 39 uses ((40−i)O + (i+1)N)/40 bytes if the previous old layer has really gone. The largest such overlap is N+O/40. The C++ check walks every step and verifies measured **simulator ownership counts** against that sum while retaining the entire worst-case allowance during staging. The independent Python check enumerates the steps from the two actual pitch formulas. MLX, native aliases and physical allocator reclamation have not been measured here.

## Interface and trust boundary

[Trial](Transition.h) is a single noncopyable simulation for a hypothetical tighter subquota of an already valid [ColdAdmission](../ProjectColdAdmission/ColdAdmission.cpp) scenario. The tests use the reviewed current AC slot identities 3 and 13 as geometry anchors and the parent test's fictitious disjoint costs. They grant no permissions to any executable. The outer comparison and real historical veto floor must hold. Unknown or observational costs, including a missing allowance for private chat scratch, never suffice. [MemoryEnvelope](../ProjectMemoryEnvelope/MemoryEnvelope.cpp) calls the unmodified [ProjectBudget](../../Sources/OscillaEngine/ProjectBudget.cpp) with the actual prompt and output sizes. Only extra padding above the planner tail enters the additional KV charge. The original fixed, model, load, initialization and scratch charges stay simultaneous. The child cutoff is exclusive. Host and KV quotas are inclusive.

1. Compare the desired path against the smaller limits. At begin, present the actual path and pitch. Either difference burns the quote and requires a separate comparison before any simulated reserve. A route change after staging has begun cancels the attempt.
2. Stage layers in order. Atomic growth and independent replacement retain every old layer through publication. A stock extension may alias its existing allocation once only when the host confirms the prefix and the complete required pitch already fits.
3. Only an explicit owner surrender plus verified prior prefix permits incremental growth. To unlock the next layer the host must acknowledge the corresponding earlier allocation, correct layer, all six planes, n+63 copied active rows, complete drain, no remaining aliases and relinquishment. A missing receipt blocks progress. A receipt for a different owner, generation, source request, lease, ledger or an already released layer gives no credit.
4. Abort retains every owned segment until explicit cleanup. If a surrendered layer is already gone the old result is lost. The partial result cannot be published or retried. A failed atomic replacement leaves the previous result intact. Publication alone does not free any retired backing. Retirement requires owner acknowledgement for every surviving layer. The protected chat allowance is separate and remains charged.

Only the serialized host can supply current authorization, the final route, unique allocation identities, trustworthy copy and release evidence, disjoint upper bounds and a live lease. The fixture advances request and ledger numbers by one for its single hypothetical continuation within that lease. Revocation prevents further publication. Cleanup requires a valid owner snapshot and cannot revive a cancelled attempt. Unresolved costs and expired scopes remain held for an external owner to reconcile. This exercise has no cross-process deduplication, allocator, real release fence, transaction rollback, prompt matcher or dispatch API.

The tighter **one-shot** command cannot actually continue. The growth example assumes a separately authorized private conversation and verified matching rows. Independent requests with changed balanced widths cannot silently reuse these rows. If a caller needs an intact prior answer after cancellation, use atomic replacement or defer. Demonstrating smaller physical peaks for a larger model would additionally require evidence for the actual matched executable, overlapping scratch, allocator caches and release across all owners. The 45 MiB difference alone would still leave the parent 32K illustrative quota short by 17,187,872 bytes even if it reduced physical peak one-for-one.
