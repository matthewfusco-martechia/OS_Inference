# Reject an undercharged model before route comparison

**The selector could accept an impossible allocation split.** The CPU counterexample moves one 16 KiB page from the model allowance into route scratch on both hypothetical arms. The request, backing IDs, unrelated reservations, process total and device total are unchanged. Across all 16 timed AC-02 tickets the original native selector returns Compare. The revised native check returns Denied with InsufficientBound for each shortfall and preserves Compare at equality. A driver stops every accepted rehearsal before preparation. No launch, reservation consumption, new predictions or device observations occur.

## Reproduce

From the research root, using Python 3.10+ and the standard library, replay public evidence without a compiler.

~~~sh
D=Research/ProjectRouteBudget
python3 -I -B -S "$D/budget.py"
python3 -I -B -S "$D/test_budget.py" -v
~~~

With the same C++17 CPU toolchain as [AdaptiveLaunch](../ProjectAdaptiveLaunch/native.py), compare the two policies and check the receipt.

~~~sh
python3 -I -B -S "$D/test_host.py" -v
python3 -I -B -S "$D/counterexample.py" | cmp - "$D/result.json"
~~~

The compiler uses only the existing CPU sources, a pinned temporary copy of each Policy.cpp and disposable output within this folder. No Metal, engine, checkpoint, tokenizer or child reader is needed. The tests also call the native audit through the unchanged C ABI. An archived exact prediction receipt for an underfunded comparison fails on the revised selector. Independent tests cover pressure, missing fallback, stale leases, identity, backing substitution, split mappings, overflow, protected chat and single-byte boundaries.

## Why the charge applies

[AdmissionProbe](../ProjectAdmissionProbe/study.py#L79) records distinct shard lengths while checking file identity across the full ten-file registration. [Its observer](../ProjectAdmissionProbe/AdmissionProbe.swift.in#L26) checks two actual mapped spans against the authorization on a 16 KiB page host. The checker authenticates the six [admission-8192-02 records](../../docs/prefill/project-cycle2/evidence/admission-8192-02/data) through [MemoryObservations](../ProjectMemoryObservations/review.py#L46) and reconstructs the [AC-02 host](../ProjectAdaptiveLaunch/launch.py#L39) and all 20 entries. It matches the ordered ten inputs, their content digests, checkpoint, tokenizer, driver, manifest and execution profile. The admission binary is different. **Only the file lengths transfer.** There is no transfer of warm process telemetry, timing, model ownership or a successful mapping attestation for a cold child.

| File bytes | Full mapping policy charge |
|---:|---:|
| 5,354,381,380 | 5,354,389,504 |
| 2,953,517,136 | 2,953,527,296 |
| 8,307,898,516 | **8,307,916,800** |

[OSC_METRIC_MODEL](../ProjectAdmissionMetrics/AdmissionMetrics.h#L25) charges page-rounded mappings once in the full-mapping ledger. Do not add the charge to the process sample or count no-copy views twice. With the existing independent-reader capacity, mapping plus CLI KV needs 8,756,183,040 / 9,865,052,160 bytes at 8K / 32K. Protected chat KV adds 117,964,800 once to the combined host allowance. Fixed, initialization, temporary workspace, route scratch, foreground scratch and any other simultaneous use remain separate obligations. The measured process peak can veto a claimed process allowance. It cannot certify it.

## Scope of the change

[Policy.cpp](../ProjectAdaptiveDispatch/Policy.cpp#L98) already verifies both leases, canonical backing uniqueness, identical non-route charges, pressure and ceilings. The new check sits immediately before Compare. It scopes the floor to the exact AC-02 checkpoint and plan, relying on the existing 16 KiB geometry guard. The identical MODEL class is checked once by saturating subtraction from the two rounded constants, avoiding an unchecked sum. A different future profile cannot inherit this floor. The existing audit calls advise again. The C ABI and result codes stay intact.

The [counterexample](counterexample.py) uses synthetic independent fixed, route, other-host and protected foreground scratch reservations with separate backing IDs. It reuses the original ticket contracts. The full-replay totals for the 32K alternative are 12,026,118,144 process bytes and 12,278,300,672 host bytes both before and after that transfer. Both satisfy the numerical cutoffs. The original policy's false Compare is a demonstration of malformed class accounting under simulated grants. A correctly verified real owner must reject such a grant independently.

The applied patch changes one native behavior and six exact pin references. The direct consumers are ProjectAdaptiveLaunch/native.py and ProjectRestoreAdmission/check.py. The former updates the pin in ProjectAdaptiveLaunch/launch.py, which in turn updates the pins in ProjectBoundedRoute/route.py, ProjectColdAdmission/replay.py and its README. The [generator](budget.py) accepts only a complete original or complete proposed source set. It reverses the single anchored edit in memory and verifies every original digest before reconstructing both CPU versions. No repository history, private checkout or older executable is needed.

To inspect the patch without writing any file, run

~~~sh
python3 -I -B -S -c 'import runpy,sys; sys.stdout.write(runpy.run_path("Research/ProjectRouteBudget/budget.py")["proposed"]())'
~~~

The SHA-256 is d291a3579d5a424f5d0ac7d3032bbeb78875409b120ddd4ea16549ef260e844d. The tests replay both original and proposed source chains in memory and check dependent pins. The revised chain is present in this review. Replaying the old and new versions requires no change to the working tree.

**No whole-device bound is established.** The check covers the aggregate model class only. It cannot verify that each backing has the stated size, that a loaded-reader reservation also covers a fresh CLI, or that arbitrary future mappings use this layout. [BoundedRoute](../ProjectBoundedRoute/README.md) still needs verified descriptors, lifecycle and independent ownership. [LaunchFootprint](../ProjectLaunchFootprint/README.md) records observations only. [ColdAdmission](../ProjectColdAdmission/README.md) remains a separate scenario checker. Operational use still requires trusted disjoint limits, hardware capability, serialized custody and an authorized deployment. None is inferred here.
