# Connecting one project reader to the prefix registry

The [earlier Swift witness](../ProjectPrefixDrain/Reader.swift.in) allocated a new observer from an opaque key. An observer with matching fields cannot report on a mapping created with another observer. The [registry](../ProjectPrefixRegistry/PrefixRegistry.cpp) also deliberately rejects the ordinary gate's implicit settlement callback. A mere change to the allocator would strand the first transition before the second agent.

This opt-in overlay makes one trusted host own the original gate, registry and credential checks. Prefix creation uses the exact watch returned by Registry::open in the same synchronous call. Swift receives the original native mapping and never receives a raw watch. The original MLX and Metal finalizers update only the drain state. An owner actor calls progressPrefix on the reader's existing serial lane. Each operation returns before that actor can suspend.

**Release is off.** This adds a host interface and an isolated source overlay. It supplies no production authority, grant, allocation bound, fallback dispatch or launch approval. The [device wrapper check](../ProjectPrefixDevice/README.md) covers a separate 512-row test geometry. Its receipts cannot satisfy this 30,660-row host transition.

## Reproduce the CPU checks

From the review root, use Python 3.10+, C11 and C++17 with POSIX pages and threads.

~~~sh
R=Research/ProjectPrefixBridge
python3 -I -B -S "$R/check.py"
~~~

An optional argument --engine PATH selects the pinned Sources/OscillaEngine directory. The default check compiled only portable units, passed 1,090 assertions and unmapped 15 test pages. The fixture substitutes just the model metadata and native creation call, one anonymous page per mapping, a checked unmap shim and a synthetic trusted ledger. It links the real bridge, registry, drain, gate, width guard, admission metrics, envelope and both approved budget implementations. No model loads, real payloads, native reader execution or memory savings are measured.

With the exact combined sibling, the following additional check renders both complete reader overlays in memory. It verifies that the disabled path, authorization challenge, MLX borrow, generation and publication are preserved. The last command is an optional macOS Swift typecheck for the queue owner. It takes existing Release modules and checks the two MLX package revisions in SourcePackages/workspace-state.json. That metadata cannot attest compiled dependencies. The typecheck never links a model executable.

~~~sh
python3 -I -B -S "$R/check.py" --combined ../project-combined
python3 -I -B -S "$R/typecheck.py" --combined ../project-combined --xcode "$XCODE"
~~~

Generated source inventory digests are pinned in [typecheck.py](typecheck.py). The source generator returns bytes only. For inspection, invoke stage.py --combined ../project-combined --layout g64 or k32. No existing experiment, source or build recipe is edited.

## Contract for the host

1. On a trusted serial host, derive a separate [OscPrefixBridge](PrefixBridge.h) per authenticated reader. Initialize only from a fresh empty snapshot. Keep the bridge and reservations alive through reader cleanup. Never recycle grant, scope-generation, backing, binary or reader identities. The process-local lane tag is an additional replay guard. Opaque pointers and cursors stay inside this host.
2. Implement the existing [live authority](../ProjectLiveAdmission/README.md) obligations including independent cold-load, current grant, lease, disjoint scratch, model and device checks. The additional snapshot must authenticate the current ledger and all attached bindings. permitsMapping checks the exact model, canonical scope and authorized public portion of the actual request. Never trust a client-supplied match or authorize by text alone. The reader already validates scope, shard lease, chunk alignment and revocation.
3. The Swift ProjectBridgeAuthority supplies both the bridge and its gate from osc_prefix_bridge_gate. The reader checks pointer identity and keeps the authority alive. An outer begin or detach requires a clear previous transition. A genuine nested foreground job keeps the parent's reservation and still executes the ordinary gate checks. A preflight result cannot substitute for grant consumption. Approvals and ledger changes must remain serialized during each non-reentrant call, including between the reader authorization check and C++ reconciliation.
4. After each completed or aborted outer operation, call reader.progressPrefix(scope:) before any next outer operation. A null cursor is a new presentation, or a read of an existing window. The reader checks its own held inventory against the gate. The bridge checks the trusted host snapshot, including chat owner, backing, active rows, width and epoch. No raw callback receives an actor, authority, receipt or acknowledgment pointer.
5. For ordinary attached-prefix or private transitions the host may reconcile only after independently confirming all outstanding charges. Pass an empty Ack with no side effect if any proof is missing. Before settlement confirm the exact prior and current claims, private backings, authorized retained state, any transient scratch and independent platform drain requirements. A valid Ack must be atomic for this transition and newer than the ledger previously seen by the gate. A malformed nonzero Ack permanently stops the bridge.
6. Release A and B only with the original prepareRelease and releaseBackground challenge. Keep the private chat attached. For this isolated detach, or a clean unpublished CREATE rollback, an owner must use separate calls as shown below. The evidence is local to the original transition. A caller cannot pay a second time by replaying a previously successful report.

| Status | Owner action |
|---|---|
| CLEAR | No pending transition. Run the ordinary admission checks for any subsequent work. |
| HELD | Retain every reservation. If independent evidence changes, present again without a cursor at a safe reader boundary. |
| POLL | Keep this exact cursor. At a later serial boundary submit it to progressPrefix. While any view or its callback token survives, the same cursor remains pending. |
| PROOF | The registry observed physical release. Only the successful take reports observedPrefix. Preserve gatePending in full. Submit the new cursor separately for independent host reconciliation. |
| STOPPED or thrown mismatch | Do not launch, credit, retry a generation or reuse the reader on this result. Preserve outstanding charges for trusted cleanup. A rejected foreign cursor cannot invalidate the rightful owner's still-pending transition. |

A nil cursor never advances an existing POLL or PROOF. No callback or timeout can settle a window. The reader checks Task cancellation before a progress step and returns a completed observation even if cancellation arrives mid-step. A generation cancellation still uses the original abort. An interrupted CREATE with a committed child cannot masquerade as a simple rollback. A failed mapping, wrong finalizer, disputed backing identity, authority drift or ambiguous payment keeps charges. An attempt abandoned before the watch opens can remain held indefinitely. The trusted shutdown path calls osc_prefix_bridge_stop and revokes the gate. Delayed wrapper tokens keep only native drain state alive. Permanently quarantine unresolved reservations across teardown.

The private fallback field is a **hypothetical KV-only** projection. Zero means unavailable. With a 512-row chat and two 2,560-row private tails, fallback plus reserve projects 3,150 → 1,800 MiB at G64 and 3,325 → 1,900 MiB at K32/V64. Only the public mapping changes that diagnostic. The original full charge remains pending until independent settlement. A crossing below 2,560 MiB cannot authorize an allocation. Do not add gatePending and otherPending together.

## Hook for a separate future validation

Use stage.sources(combined, layout) on a new private host and bind its new binary identity independently. Include PrefixBridge.h through the native module alongside the other three headers. Enable OS_PROJECT_PREFIX_BRIDGE, OS_PROJECT_PREFIX_DRAIN, OS_PROJECT_LIVE_ADMISSION, OS_PROJECT_BACKGROUND_RELEASE and OS_PROJECT_COMBINED together. Use the matching native prefix and Metal sources, with the [two-planner symbol separation](../ProjectLiveAdmission/README.md) for K32. Do not include fixture files. The authorization protocol and bridge are abstract. Existing hardware hosts have no trusted implementation of all those obligations.

Only after those independent proofs exist, test each layout and issuer separately. Use approved complete 30,660-row public prefixes and the same verified 32,704-token requests. Bind every call to the original credentials, retain the latest private chat and compare all original IDs, active hashes and held bytes before and after release. Hold a real no-copy view across the first poll. Require zero retired bytes and a blocked new begin both before and immediately after its final callback. Require exactly one observed prefix on a subsequent actor poll, the original charge still pending, and no admission until a separately reconciled acknowledgment. Challenge wrong scope, stale generation, swapped same-sized chat, cancellation before proof and cancellation between proof and settlement. Repeat with A and B reversed and an independent owner. Never transfer a test watch, cursor, credential or credit between trials.

The one-page CPU tests cover these control transitions with artificial credentials. They do not test actual kernel use, GPU completion, end-to-end payload fidelity, physical capacity, concurrency beyond the stated lane contract, persistent recovery or product authorization.
