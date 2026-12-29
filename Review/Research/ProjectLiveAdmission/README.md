# Live project admission adapter

This is a reader-side veto for a serialized, initially empty 32,704-token project reader. It joins the [width planner](../ProjectWidthAdmission/WidthAdmission.h) to actual admission, publication, cancellation and owner release. It cannot launch a model or supply an allocation guarantee.

## What existing hardware enforces

The combined ProjectReader at 17f588f checks scope, the active checkpoint lease, matching complete public chunks, cancellation and the physical KV cap in admit(). The limit is 2,560 MiB. A private foreground job uses its reserved space once. Earlier K32 builds change the geometry, including the reserve. The [inventory overlay](../ProjectWidthInventory/stage.py) observes these decisions. It does not enforce a whole-device bound or grant consumption. [AdaptiveLaunch](../ProjectAdaptiveLaunch/README.md) has a separate pre-spawn consumption hook for fresh private CLI requests only. Neither is proof of a live, reserved project reader.

Dropping the last dictionary entry need not free the underlying pages. In particular, ProjectMapping.rows captures self in a no-copy view. Detached views, command buffers and the allocator may outlive a logical release. Nothing in a peak observation proves that a specific reservation has drained.

## What passed

The 285 C++ assertions exercised the host boundary. Two separate Swift test executables linked the actual G64 and K32 planners to that same guard and used a simulated owner to reserve a prefix and two private histories. The Swift caller must link the correct public planner even when the guard links both internally. Both layouts accepted the exact budget and deferred at one byte below it. A modified chat allocation was denied. Publishing a branch twice or reusing a cancelled ticket failed.

| KV geometry | B over A and a private ticket, including reserve | At a 1,800 MiB KV ceiling |
| --- | ---: | --- |
| G64 | 1,710 MiB | Accepted, then cancelled |
| K32/V64 | 1,805 MiB | Deferred |

The [Swift type check](typecheck.json) also passed on the full project reader, with the guard on and off in both layouts. Only the CPU fixtures were linked and executed. The full reader still needs a host capable of proving capacity and retirement. No model loaded, no observed memory saving and no release approval.

## Reproduce the checks separately

From the review root, use a C11/C++17 compiler, Python 3.10+ and the existing source folders.

~~~sh
R=Research/ProjectLiveAdmission
python3 -I -B -S "$R/check.py" --engine "$PWD/Sources/OscillaEngine"
~~~

On macOS, append `--swift` for the two small CPU clients. The C++ fixture compiles the private test bridge only for those clients. Never include `test.cpp`, `BridgeTest.h` or `BridgeTest.swift` in the engine.

The portable test compiles only the C header, live adapter, pinned WidthAdmission, AdmissionMetrics, MemoryEnvelope and both versions of ProjectBudget.cpp in a temporary child. It tests the actual C entry points with a unit-test implementation of the resource authority. The tests include stale consumption, wrong ownership, restart after detach, interrupted acquisition, missing bounds, child cancellation, publication rollback, newer ledger observations, duplicate settlement and one-byte-short limits. The test charges are invented. No device data enters the test.

The following optional source test needs the exact combined sibling. It renders both reader variants in memory and checks disabled-source identity, order of the real admission and publication hooks, paused accounting, revocation and owner release. It does not compile Swift.

~~~sh
python3 -I -B -S "$R/test_reader.py" --combined ../project-combined -v
~~~

With the pinned Release dependencies, type-check the complete Swift source set separately.

~~~sh
python3 -I -B -S "$R/typecheck.py" --combined ../project-combined --xcode "$XCODE" | cmp - "$R/typecheck.json"
~~~

## Host integration

* Use reader.py's render(combined_path, "g64") or render(combined_path, "k32") in a new private host. It returns replacement bytes for ProjectReader.swift from that exact combined or SharedKeys source set. Keep the corresponding original native layout. Without OS_PROJECT_LIVE_ADMISSION the original reader is embedded unchanged. Enabling it requires OS_PROJECT_COMBINED and OS_PROJECT_BACKGROUND_RELEASE. The supported reader has no attached live inbox. Partial hits, archives, other widths, unsupported owners and recursive foreground service cannot obtain a grant here. Preserve the original reader as an independently authorized fallback. Never auto-retry an uncertain operation.
* Import the C part of [LiveAdmission.h](LiveAdmission.h) through the host bridge. Link the C++17 sources used by check.py. WidthAdmission and MemoryEnvelope must resolve osc_project_budget to G64 and osc_project_budget_k32 to the reviewed K32 planner. For a K32 host retain its existing osc_project_budget symbol for Swift. Compile the adapter's stock G64 budget and its private C++ consumers with -Dosc_project_budget=osc_project_budget_g64, and link a second copy of the K32 budget with -Dosc_project_budget=osc_project_budget_k32. Do not apply either rename to the reader or its normal KV preflight.
* The trusted ProjectAdmissionAuthority supplies a borrowed OpaquePointer to one OscLiveGate and owns it beyond reader destruction. Construct it from a fresh authenticated snapshot. The source field binds the geometry parent. The separate binary ID must bind the actual new executable. The reader, device, profile, lease, generation, scope and three distinct slot-owner IDs stay fixed. The owner must serialize everything on a single non-reentrant device ledger, including grant changes, checked publication, detach and settlement. It must keep reservations alive through errors and process cleanup. The gate is not a lock.
* Implement Authority from the actual trusted ledger. holdsReader must confirm a separately admitted cold load and initialization before NativeHandle creation. observe must resolve the actual borrowed IDs, role and scope, and current disjoint allocations and scratch bounds. Request IDs increase per slot. Flight, new prefix and private backing IDs are distinct, canonical and monotonically allocated above all earlier issued IDs. The two observations must agree exactly. acquire atomically checks and consumes the specific current reservation or makes no change. current must be a cheap non-reentrant grant, lease, pressure and hold check on the same monotonic clock, including when called from a token callback.
* The nested ticket inherits the parent's frozen ledger, shifts parent scratch to paused and reserved chat scratch to the ticket, and keeps the full in-flight KV allocation. The child's acquire transfers existing reservations. Never add the child's whole-device total to the parent's. An observed newer ledger invalidates that parent. A replacement keeps all earlier state charged until release. For K32, B over A and chat needs 1,805 MiB including the 118.75 MiB reserve. The naive G64 calculation over those same held bytes would accept a 1,800 MiB limit.
* mayDetach must independently approve the exact current reader and requested removal. The existing epoch and owner challenge still runs for a background release. Settlement identifies before and after bindings, outstanding reservations, commits, aborted attempts and remaining KV pending physical release. The latter is **not** the non-KV scratch or a memory measurement. Return a matching Ack only after explicit drain and backing retirement, reconciliation of every retained allocation and release of outstanding scratch. No credit on stale, missing or wrong acknowledgments. The next outer begin checks this barrier. The owner must also explicitly settle after final teardown, including lost authority or failed work. Neither destructor nor timeout grants credit.

The current platform observations cannot supply those independent cold-load, live scratch, pressure and physical retirement guarantees. No default authority is provided. The guarded reader therefore remains unavailable for hardware use until the real owner supplies those guarantees and the isolated bridge passes native integration review.
