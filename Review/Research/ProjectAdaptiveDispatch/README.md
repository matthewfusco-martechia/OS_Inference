# Can the faster archived route fit alongside the verified fallback?

**This is a C++17 rehearsal of the dispatch decision.** It links the [two observed profiles](../ProjectRouteEvidence/README.md) to the [host resource checks](../ProjectAdmissionMetrics/README.md). It uses a real, unchanged KV planner and simulated reservations. The code never loads a model or launches the engine. Neither archived profile qualifies for live use.

## Decision

The hypothesis is that matching a length and device name alone is insufficient. The first counterexample is the cache capacity. On these two inputs the project reader and the timed CLI used the same cache format but reserved different numbers of rows.

| Prepared input | Balanced width | Project tail rows | Timed CLI rows | Extra charge | Faster archived route | Four timing pairs |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 8,192 | 2,048 | 8,704 | 9,728 | 45 MiB | `m5extended` | 10.320 → 8.255 s |
| 32,704 | 2,044 | 32,768 | 33,792 | 45 MiB | `m5attnl` | 54.256 → 45.091 s |

All rows cost 46,080 bytes. Start from the planner's exact partial result, including the protected chat capacity. Add the difference between the recorded allocation and the project tail once to each ceiling test. Rehearsing with the exact byte ceiling allows comparison. At one byte less, either ceiling separately defers the pair even when the smaller project-only calculation fits. The two candidate processes execute separately and cannot share one reservation. Each needs the same verified resident ledger and its own additional scratch.

## Contract

Call [advise](Policy.h) on one immutable snapshot while its owner holds the device lane. The function returns a proposed comparison and reasons. The host still owns authorization, evidence collection, serialization, reservation and release.

* **Denied** includes missing authority, unavailable fallback, inconsistent or expired receipts, a changed control, arithmetic overflow and a claimed whole-process bound below its archived sample.
* **ExistingPolicy** returns control to the ordinary policy for live requests, other devices, battery power, new input identities, other builds, different cache geometry, reuse, concurrent work or changed limits. Every normal permission and resource check still applies.
* **Defer** covers pressure or either route exceeding a quota. A peak sample can veto comparison. It can never establish how much scratch is safe.
* **Compare** names the faster archived alternative for an explicitly requested offline replay. The two routes must both fit. No result starts a job. There is no list of approved live alternatives here.

The caller supplies the route and prompt identities twice, from the request and from the trusted reservation resolver. Bind all underlying bytes, prompt, configuration, lease, device, generation and ledger revision before issuing those values. The resolver owns the ID mapping and disjointness of physical backing. An untrusted caller cannot prove these facts by inventing matching numbers. Bounds must cover all non-KV costs, other reservations and route scratch with no overlap. The fixture protects at least 112.5 MiB for chat KV plus separately reserved scratch. KV and total limits can vary in the edge tests. Supplied bounds are hypothetical. The [stock admission observer](../ProjectAdmissionMetrics/README.md) provides only the project part of this computation.

[Audit](Policy.cpp) rechecks a recorded execution against that snapshot. The reservation must still be current at dispatch. After dispatch the owner must keep it until completion or confirmed drain. Verify the build and settings, marker, prompt and prediction digests, allocation and zero reuse. The original plan expected an empty marker, so the control relies on binary identity and recorded command metadata. The alternative has a positive execution marker. Time runs from prepared-ID execution to the first prediction. Real elapsed time is verified in the [archived comparison](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json). There is no independent hardware, driver or package attestation here.

## A counterexample from review

An early check compared process samples against a total containing headroom for a future chat. At 8K, a hypothetical 800 MiB of control scratch gave a 10,145,497,088 byte process allowance. The recorded sample was 10,236,822,584 bytes. Including chat headroom raised the total to 10,330,570,752 bytes and hid the shortfall. The current check compares each route's sample against resident non-KV bytes, route scratch and its actual KV allocation alone. Protected chat and unrelated reservations still count against the total allowance. Each route now rejects a declared process bound one byte short even if the combined amount looks sufficient.

## Reproduce

Run from the review root with Python 3.10+ and C++17. The check verifies source and evidence digests, compares regenerated profiles, compiles a temporary CPU harness, and passes each archived row to the native checker. A split checkout can specify `--engine PATH/TO/Sources/OscillaEngine`.

~~~sh
python3 -I -B -S Research/ProjectAdaptiveDispatch/check.py
~~~

The 503 checks exercise both lengths and tasks, wrong routes, stale authority, mismatched backing IDs, changed prompts, overflow, exact byte boundaries and the 16 timed receipts in both execution orders. The test reconstructs the original per-arm sums of first-ID times from the recorded deltas. Absolute clock origins, host grants and workspaces are test data. No new first-token times were collected.

The [independent replay](../ProjectRouteBudget/README.md) found that conserving the total can still leave the checkpoint underfunded. The selector now requires at least 8,307,916,800 model bytes on these exact profiles. The two comparison arms share the same model charges. Surplus route scratch cannot make up a missing model byte. This lower bound alone cannot authorize a launch.

The timed control and alternative both answered only two of four requests correctly at 8K and zero of four at 32K. The four active-cache diagnostics cover dictionaries alone. Keep the [full quality and release checks](../../docs/prefill/project-cycle2/ROADMAP.md) open. Before live dispatch, measure and bound disjoint costs, verify the real selected and executed routes in a matching application build, reproduce all active state and answer checks under both orders, and qualify on unseen inputs when eligible.
