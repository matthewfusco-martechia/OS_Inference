# Project KV width admission

[WidthAdmission.h](WidthAdmission.h) is a C++17 preflight for the two-slot 32,704-token research reader and its private chat. It makes no selection, modifies no reader and returns no execution permission. [AdaptiveDispatch](../ProjectAdaptiveDispatch/README.md) still excludes held or shared project state. The [standalone width study](../ProjectNativeWidths/README.md) used a different physical pitch of 33,792 rows. Using that pitch here would misstate the project cost.

## Reproduce

Run from the research root with Python 3.10+ and a C++17 compiler.

~~~sh
python3 -I -B -S Research/ProjectWidthAdmission/check.py
~~~

For a split checkout, append **--engine PATH/TO/Sources/OscillaEngine**. The driver checks source digests and links only the two project budgets, [MemoryEnvelope](../ProjectMemoryEnvelope/MemoryEnvelope.cpp), [AdmissionMetrics](../ProjectAdmissionMetrics/AdmissionMetrics.cpp), the guard and its CPU test. It compiles the unchanged G64 planner and the exact two substitutions used by [SharedKeys](../ProjectSharedKeys/stage.py) in a temporary child, renaming only the second link symbol. It checks the resulting K32 source hash. No MLX, model, collector or hardware execution is involved.

The unit runs 321 assertions. The Python driver cross-checks 44 simulated admissions and final active and stored rows against [the independent K32 ledger](../ProjectSharedKeys/ledger.py). This covers the 14 parent schedules and five [receiver schedules](../ProjectSharedReceiver/README.md), including reversed owners, cancelled attempts, retries and explicit release after deferral. The test uses 64 emitted IDs on forced cases and invented shorter counts of 17, 31 and 7 on natural cases. This tests accounting, not predictions or stop quality. No failure causes silent eviction or conversion of a branch.

## A false admission at 1,800 MiB

With 40 layers, eight KV heads and 128 channels, the G64 six-plane widths are 64, 4, 4, 64, 4 and 4 bytes per head per row. K32/V64 uses 64, 8, 8, 64, 4 and 4. Multiplying by 320 gives 46,080 and 48,640 bytes per row. The value planes still require the 512-row alignment on 16 KiB pages.

The accepted K32 public prefix contains 30,660 authorized IDs in 15 balanced chunks of 2,044. Its physical capacity is 30,720 rows. A private agent tail with 64 output slots takes 2,560 rows. A 160-token chat with 64 output slots takes 512 rows. Holding that mapping, A and chat costs 1,567.5 MiB. B adds another private tail and must leave space for a future maximum chat.

| B admission over the same held K32 state | Tail MiB | Reserve MiB | Required MiB | At 1,800 MiB |
|---|---:|---:|---:|---|
| Stock formula applied to both new charges | 112.5 | 112.5 | 1,792.5 | Incorrectly fits |
| Only the reserve corrected | 112.5 | 118.75 | 1,798.75 | Incorrectly fits |
| K32 physical charges | 118.75 | 118.75 | 1,805 | Defer |

The first two rows are deliberate negative controls. The actual K32 requirement is 1,892,679,680 bytes. A ceiling of 1,892,679,679 fails. Exact equality fits the KV gate. Both tests preserve the old slot. This lower hypothetical limit illustrates an error that would be hidden at the regular 2,560 MiB cap.

| Independent reader state | G64 MiB | K32/V64 MiB |
|---|---:|---:|
| Fresh fully private agent, including reserve | 1,552.5 | 1,638.75 |
| Receiver including old chat and future reserve | 1,710 | 1,805 |
| Retained mapping, both agents and small chat | 1,597.5 | 1,686.25 |
| Replace A while retaining all three prior slots and reserve | 1,822.5 | 1,923.75 |

A maximum 2,048-ID private chat with 256 outputs takes 2,560 stored rows. During a paused replacement it spends the reserve once. The caller must still pay for the old chat, the previous private A, the other agent and the unpublished replacement. This large chat is a synthetic stress input, outside the real command allowlist. The 160-ID ticket is the reviewed fixture.

For **fresh independent** private readers, a limit from 1,627,914,240 through 1,718,353,919 bytes fits only G64. One byte lower fails both. At 1,718,353,920 bytes both KV requests fit. These thresholds concern KV only. A smaller footprint does not imply equivalent answers. A cross-width fallback requires a separate authorized original execution and its own complete accounting. There is no switch of an existing reader and no automatic release.

## Interface and trust boundary

1. At the serialized reader's admission hook, resolve an authenticated **Snapshot**. Its current identity includes device, reader, lease, generation, checkpoint, profile, binary and source identity. Scope refers to the common account and project. The execution-specific lease is separate. The guard pins the original combined source inventory or one of the two K32 project stage hashes and matches the exact execution label, plane order, coefficient width, bits, row extent and page size. Each retained backing has its own matching identity. Physical headers must come from the host that actually owns those allocations.
2. Supply a **Call** and a separately issued, current grant for the exact job, prompt, owner, slot, scope, revision, work, size, generation and ledger. Only a verified full public hit or a separately authorized creation may specify shared rows. Edits, partial restores, stale mappings, unknown layouts, missing or duplicate allocation IDs, invalid chat sizes and revoked or expired grants fail closed. The host must verify all public token IDs and authorize the grant before this check. Opaque numbers are equality witnesses and cannot authenticate untrusted inputs.
3. Call **osc::research::width::inspect(snapshot, call)**. The result exposes the actual planner input, physical budget, already held active and stored rows, and the displaced private allocation included in those charges. Active private rows equal prompt length minus shared length plus emitted count minus one. Count shared active rows only once. A parked parent contributes its exact unpublished extra bytes, verified against a separate current grant and reservation. The parent's temporary public-construction chunk and its later private tail never coexist. No prior slot is subtracted on the assumption that a replacement succeeds.
4. A KV refusal gives **KVShort**. A KV fit without trusted disjoint device bounds gives **Unknown** and an unavailable total represented by zero. With bounds, supply **reservedFor** from the independent reservation, along with the metrics key, input, disjoint charge IDs and expiry. The unchanged metrics adapter checks a real stock geometry control with the physical reserve and held amounts already set. The guard verifies the exact K32 planner against that control, replacing only the new physical allocation delta in the device total. It checks overflow and every held backing ID. A confirmed total yields **TotalShort** or **WithinBounds**. Malformed, stale or mismatched inputs give **Invalid**.
5. **compareFresh(originalSnapshot, originalCall, candidateSnapshot, candidateCall)** returns two independent preflights. Comparison requires complete proofs, zero held or paused work, identical request and protected non-route resources under one device snapshot, and distinct reader, route, profile, binary and execution lease IDs. Either result may defer. A stale route can never lend its authority, memory or success to the other. Keep the original path independently gated.

All job IDs, grant provenance, clock monotonicity, snapshot serialization and alias detection ultimately depend on a trusted, non-recycling host ledger. The same reader generation is required for all retained state. Revoke or invalidate the observation on any state, owner, limit, pressure, route, reservation, generation or grant change. Revalidate under the same lock immediately before allocation, at interruption and before publication. Retain charges through failed work, command drain and explicit owner cleanup. The prototype performs none of those live state transitions.

Device totals in the unit use fabricated disjoint charges, including 8 GiB for the model. The [observation probe](../ProjectAdmissionProbe/README.md) cannot supply a validated scratch upper bound. Mapped spans, measured RSS, MLX active bytes and footprint counters may overlap. They cannot be substituted for the reservation ledger. The next useful test would reconcile the authenticated execution and actual per-plane backing inventory with the physical solver at the original admission hook, leaving every existing decision unchanged.
