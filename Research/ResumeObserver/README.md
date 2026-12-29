# Resume A observation

**Hold for post-migration review.** This directory composes a disabled native observation over the frozen edited-tail and admission proposals. No reader, lease or archive supplied by this workspace can arm it. There is no build, runner, launch permission, release credit or passing outcome.

## Reproduce offline

From this directory run the three isolated standard-library checks.

~~~sh
python3 -I -B -S stage.py
python3 -I -B -S test_observer.py
python3 -I -B -S examples.py
~~~

`stage.render()` returns the unchanged previous source slice in memory. Only `stage.render(observe=True)` composes the diagnostic. The first command prints hashes. It never writes generated source. The second checks the actual placements and synthetic counterexamples. The third prints arithmetic from made-up bounds and receipts. The only relocation supported by the stage is the reviewed sibling naming convention `ResumeObserver`, `EditedAdmission` and `EditedTail`, with the original parent source pins.

| In-memory inventory | SHA-256 |
|---|---|
| Edited admission | `98b7244657cc8eb55d8b408d456ba6fe2359cb4f6da7ee13b8e2ce15b6fbece9` |
| Observer | `cac5c42de7041a82138a69c8513338eb87eb26194abaec10cdd65d630abd59b4` |

The only composed changes are ProjectReader.swift and its private OscillaEngine.h C importer. The observer calls the existing edited `osc_project_budget` and `osc_compare_edited_shadow` directly. Its result can veto work. Its run bit must always be zero. The existing authorization and original budget must both hold for any earlier step.

## Where the missing comparison belongs

A verified 16,352-row fitted prefix is held in a 16,384-row map. The first A turn is admitted before a private ticket exists. At the 18,396-row boundary A has processed 2,044 local rows. The child uses the original serial lane, foreground guard and synchronization point. A's existing bank is charged once as in-flight. Its evaluated holder stays alive across child return and completion.

The child pool drains before the original synchronous completion callback. After that callback the reader checks cancellation, grant and owner identity again. At this exact point the original caller could have continued A with a ticket resident and a new scratch budget. The overlay quotes A under the original request and reservation with a newer ledger. It never takes a second grant, never allocates another A, never sends a second reply, and **stops before any additional A write or callback**. The deliberate terminal error is `ProbeStop.quoted` when the numbers fit. A deficit, unsupported grant or malformed reply also stops the attempt. B and replacement are out of scope.

[Boundary.swift.in](Boundary.swift.in) contains the actual transition. [Hooks.swift.in](Hooks.swift.in) binds live inputs, checks owner handles, samples current and lifetime physical footprint and borrows the sealed charge array for one synchronous C call. [Observe.swift.in](Observe.swift.in) retains bounded, value-only observations and checks canonical IDs and transfers. It stores no prompt, sampled token, tensor, archive, callback, object address or private handle.

* With a committed ticket, slot 2 has 2,303 active private rows at pitch 2,560. Charge the whole ticket once as held. The same A is incoming with zero flight bytes. The separate 122.5 MiB future KV bank and positive protected foreground scratch survive every point.
* After a cancelled unpublished child, no slot 2 may appear. Its original reservation ID and full charge must now be in other KV in the live call, the independent bounds and the disjoint charge list. The host must perform that transition **before** supplying the new call. Missing evidence stops the probe. A child that never reached admission cannot establish a resume quote.
* Without retirement evidence, carry the previously charged restore scratch into other scratch. A route scratch transfers to paused during the child. At resumption keep both paused and child scratch under the same IDs in other scratch. Price only additional disjoint work as the resumed route. Require monotone carried obligations and a separate future reserve. This conservative test can reject otherwise viable reuse.
* Cancelling A or revoking the grant inside the successful completion callback preserves the published child and prevents the next quote. No cleanup or reset is performed by the probe. The observer never converts a lost branch reference into retirement credit.

A single-owner supervisor must retain the journal across the private reader's lifetime. The first terminal error is sticky. The journal keeps the raw budget before checking terms and the numeric sample before interpreting it. It records delivery count, callback count, completion clock, committed slots and terminal clock. Failures before the journal is acquired, failures of the outer scope guard and process exits must be retained by a separate supervisor. The journal is in memory only. The examples use normalized synthetic checkpoints and are not a live log verifier.

## Falsifier and remaining work

The compact example includes 1 MiB of unrelated KV. Its charged KV at resumption is 1,774.75 MiB in both the retained and four-callback cancellation cases. Accounting for the same backing in two categories would overstate it, and silently deleting the cancelled reservation would understate it. The synthetic non-KV ledger preserves 128 MiB future scratch and 128 MiB of prior route charges. With 721.25 MiB incremental resume scratch the sum reaches exactly 12 GiB. That exceeds the strict ceiling by one byte while the earlier estimates fit. One byte less gives only a terminal quote. The examples also test a denied pickup, A cancellation and stale authority. These values provide no physical capacity, latency, answer quality or retirement evidence.

Before an independently registered experiment, complete migration, authenticate all K32 fresh and edited controls including chat, and establish a distinct authenticated K32 archive and fit. Prior busy or partial attempts remain excluded. A future private host must bind execution and source pins to the current device, profile, model, scope, grants and generation. It must supply a single-use `ResumeSource`, intact ownership and allocator proofs, measured per-plane limits, authoritative concurrent bounds and monotonic snapshots including the post-completion ledger. No conformance is included. The C importer, numeric comparator and budget sources passed Clang syntax checks in both modes. The two generated readers passed Swift frontend parsing. Type checking, linking, physical admission and service behavior remain unverified.

A separate supervisor would need independent fresh parity and all callback IDs, final active digest and no A publication, a one-shot durable attempt record, independent lifetime and process sampling, power, swap and pressure guards, and retention of any partial failures. A no-credit stop cannot be counted as background progress. Continuing A would require a separate grant-consumption design and trial.
