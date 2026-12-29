# Admission evidence at the live reader boundary

**The sealed captures support KV accounting. They cannot supply a whole-device scratch bound.** The C interface here is an offline prototype for shadow decisions. It cannot authorize a job, create reservations or change the reader's decision.

## Reproduce

Run these commands from the review root. The first links a C11 caller, the C++17 adapter test and the two pinned CPU planners in a disposable directory here. Use `--engine PATH/TO/Sources/OscillaEngine` for a split checkout. The other commands read only sealed synthetic records and the frozen replay helpers. No model, native host, tokenizer or GPU is needed.

~~~sh
R=Research/ProjectAdmissionMetrics
python3 -I -B -S "$R/check.py"
python3 -I -B -S "$R/test_audit.py"
python3 -I -B -S "$R/audit.py"
~~~

`audit.py::review(n)` takes 8192 or 32704. It checks the paired smoke ledgers with [ProjectAdmissionReview](../ProjectAdmissionReview/review.py). Separately it uses the original [warm verifier](../ProjectLiveCheck/check_warm.py) on all 16 warm launches per length. The two binaries have the same independent control IDs and active cache digests. Their memory observations stay separate. Every archive yields `OSC_METRIC_MISSING` and null bounds.

| Warm A+B observations | 8,192 | 32,704 |
|---|---:|---:|
| Number of loaded runs | 12 | 12 |
| Increase in active MLX at return, MiB | 247.5 | 247.5 |
| Retained private tails including chat, MiB | 247.5 | 247.5 |
| Retained prefix mapping, MiB | 270 | 1,350 |
| Total retained KV, MiB | 517.5 | 1,597.5 |
| Max required KV including reserve, MiB | 630 | 1,710 |
| Loaded chats with no process sample during the call | 1 | 6 |
| Highest sampled process estimate, GiB | 9.51 | 10.90 |

The active MLX change equals the three private tails in all 24 loaded runs. Subtracting the whole KV allocation from this change would give a negative residual equal in magnitude to the mapped prefix. The measurements do not establish what MLX counted at its peak. Process lifetime RSS, footprint, the sampled residency estimate and MLX active and pool bytes overlap, use different time windows, and omit different allocations. A maximum over observations cannot certify the largest possible allocation. The short intervals without a poll are additional evidence of that gap. These counter checks confer no quality or latency qualification.

## Caller contract

Include [AdmissionMetrics.h](AdmissionMetrics.h) with the engine include directory and [ProjectMemoryEnvelope](../ProjectMemoryEnvelope/) on the header search path. Link `AdmissionMetrics.cpp`, `MemoryEnvelope.cpp` and the unmodified `ProjectBudget.cpp` once. This adapter applies only to the stock balanced G64 project reader with 46,080-byte KV rows. Exclude profiles with different pitches or staging, including the AC-02 independent reader.

~~~cpp
const auto observed = osc::research::observeMemory(live, bounds);
if (observed.status == OSC_METRIC_CONFIRMED) {
    // Supply observed.memory, observed.addedScratch and observed.estimate
    // to a shadow comparison under this same device-ledger snapshot.
}
~~~

The C entry point `osc_observe_memory(&live, bounds)` returns the same numbers. `OSC_METRIC_CONFIRMED` means that complete host-supplied evidence agrees with the live planner. Check `run` or `estimate.admission` separately. A legitimate KV refusal or a tighter device budget can produce a confirmed deferral. Missing, inconsistent, expired, overlapping or overflowing evidence returns no usable numbers. Neither interface retains pointers or calls a service.

* Build `OscMetricCall` on the authorized serial lane from the current device ceiling, monotonic clock, exact `OscProjectBudgetInput`, returned `OscProjectBudget` and acceptance boolean. Use an inclusive ceiling. A strict 12 GiB rule needs a ceiling of `(12ull << 30) - 1`. Supply a null bounds pointer when coverage is missing.
* The trusted host issues nonzero, never recycled IDs for the device, reader, profile, lease, generation, ledger revision, exact request and route. The profile binds build, machine, OS, checkpoint, precision, kernel, allocator and page geometry. The request binds slot, owner, authorized prefix, prompt and output limit. A resolver outside this library validates each binding. The adapter verifies equality and freshness. These numbers cannot authenticate untrusted input.
* Provide an immutable `OscMetricBounds` with matching identity, request, ceiling and `0 < issuedNs <= nowNs < expiresNs` on the same clock. The host must invalidate it earlier on any relevant change. Use at most 64 positive charges with one class each and unique canonical backing or reservation IDs. Aggregate many allocations into disjoint arenas only if the underlying allocator can account for their membership. Mark each **known empty** class in `verifiedZero`. Leaving a class unknown must block confirmation. Distinct aliases given different IDs cannot be detected here.
* Each route gets a separate key. Compare under one locked snapshot with identical non-route identities, ceilings, reservations, request geometry, and underlying charge membership outside ROUTE. A route that changes KV layout or resident model needs its own separately reviewed ledger. Reject an expired observation immediately before use. A status alone grants no permission to allocate.

## Collecting a defensible bound

The candidate hook is in the isolated warm research host at revision `a311ca24dce1a32eb735c7ffcaabb09661963a8d`. The following is a staging recipe for a future instrumented trial. No host is staged here.

1. In a private build only, compile the two research C++ files alongside the original planner. Add the C header to the staged OscillaEngine module map. In `Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift` lines 372–396, the live observer already receives the input, budget and decision. Lines 570–579 bind it to a job and restore the previous observer after a nested call. Attach a bounded, synchronous recorder to the private copy of `Research/ProjectSession/LivePass.swift` at `record` lines 26–33. Append every attempt before the slot dictionary can be overwritten. Pass the observer result through unchanged. No callback to a producer, I/O or GPU synchronization belongs in that hook.
2. Identify the resident model after lease validation and preparation. `Engine.cpp` lines 20–27 and 110–115 expose each page-rounded shard mapping once. `PromptReader.swift` lines 41–69 and `MetalBackend.mm` lines 89–99 create views of those mappings. Charge the full mapped extent once as a conservative MODEL reservation, deduplicating actual backing aliases. Map a second overlapping model separately. Track separately allocated transforms, tokenizer, permanent Metal allocations at lines 126–133 and 208, host baseline and allocator slack as FIXED. Include any setup allocations before admission. The raw input tensor already exists by the reader's call to `admit`.
3. Account for every outstanding allocation using allocator or arena identities through actual release. PREFIX, PRIVATE and FLIGHT must reconcile with the three live KV buckets. They are never added a second time. OTHER covers unrelated concurrent workspace and any retained pool classified there. PAUSED covers scratch still owned by an interrupted parent. FOREGROUND protects separate scratch for one future chat. At a private foreground claim transfer that reservation under the same lock, mark FOREGROUND empty, and count the active ticket's full scratch in ROUTE. Never spend a retained parent's workspace. MODEL, FIXED and ROUTE require positive evidence. Positive paused KV requires positive PAUSED space.
4. Derive ROUTE from an enforced capacity for the exact phase and geometry, accounting for temporaries, compilation, dense attention history, allocator growth and buffers still held by submitted commands. Trace acquire, reuse, completion and release on the same clock as the reservation epoch. A deterministic bounded arena or a complete allocator proof could supply this ceiling. An unobserved driver allocation, unchecked alias, or measured sample maximum leaves it unknown. If an existing pool is reused, charge only the additional capacity once and keep the pool accounted until actual release.
5. Register a fresh diagnostic workload and keep it separate from latency trials. Include idle and loaded prefill, drained decode, replacement and cancellation. At the existing boundaries collect the monotonic time, slot, opaque generation, input and output byte fields, shadow status and resource classes. Cross-check independent process samples and lifetime counters as alarms. Keep addresses, grants, tokens, model bytes and device identifiers private. Recheck reference IDs, active cache digests, scope, revocation and callback order. Preserve the original publication gate and displaced branch lifetime at `ProjectReader.swift` lines 1000–1010.

Stop on allocation beyond a bound, untracked resources, stale lease or pressure state, cancellation, mismatched identity, missed required samples, swap, any memory breach or parity failure. Retain charges through drain and cleanup. Advance the generation or ledger epoch on every change of ownership, reservation, build, pressure budget or mapping. Reacquire the snapshot after any pause or retry. No current archive supplies that complete evidence.
