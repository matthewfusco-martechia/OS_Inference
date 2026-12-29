# Does the same private chat survive creator cancellation?

[CreatorRollback](../ProjectCreatorRollback/README.md) verifies scalar identity and the original prefix witness. Its CPU authority can still attest a different storage owner when all scalar fields match. Here the control hands the fixture a different ownership block over the **same addresses and bytes** after the public unmap. Both controls settle. The guarded test rejects this substitution at publication, during rollback and before explicit private release.

This experiment has no live grant, device result, application route or release authority. The C++ helper consumes the original guarded rollback interface. Its only executable is an isolated CPU test.

## Reproduce

From the public review root, use Python 3 and a portable C++17 compiler. Supply `--engine /absolute/path/to/Sources/OscillaEngine` when those two public budget sources are elsewhere.

```sh
python3 -I -B -S Research/ProjectCreatorOwner/check.py --sources
python3 -I -B -S Research/ProjectCreatorOwner/check.py
```

The first command hashes the source inventory in memory. The second compiles copies in a disposable directory and tests both layouts. It checks that omitting either guard rejects the helper. It does not build an engine or access MLX, Metal, hardware registers, a model or any prompt files.

| Inventory | SHA-256 |
| --- | --- |
| Pinned rollback overlay | `48b0d7f8a6502047f695d4627cf5b0af1ea7da5f48bd066b9f1ae5fdfb819925` |
| CreatorOwner.h and CreatorOwner.cpp | `bf1e582ee653723b1b7e70aede5d9db467bd122edf5a4b14baad0ca1d5bfd463` |
| Complete portable unit inputs | `344a5fc2140b11566b9858a0b27ddd286752ae993c75c3514c6b15349b723fde` |

The local run passed 53,920 checks. Four successful cancellation cases used both finalizer orders for G64 and K32/V64. Two scalar controls reproduced the missing ownership check. Forty-eight adversarial cases withheld or quarantined the disputed operation. These include a stale generation, an alternate control block at the original address, a swapped final plane, overlap, a wrong stride, early or ambiguous cancellation, a generic abort, revocation during reconciliation, an incorrect acknowledgment ledger and denial at detach. The test also challenges direct lower-level detach, duplicate cancellation, stale cursors, early B admission and a retained final plane.

## What owns each byte

The public map follows the original one-page CPU substitution. Its logical pitch is 30,720 rows and its charge is unchanged. Only the registry can collect its witness. There is no new evidence about a hardware unmap. [PrefixDevice](../ProjectPrefixDevice/README.md) and [PrefixJoint](../ProjectPrefixJoint/README.md) are separate prerequisites.

The CPU fixture allocates one complete 512-row private backing at a time. Its 240 disjoint planes each cover eight heads. Per-head row bytes in K then V order are 64/4/4/64/4/4 for G64 and 64/8/8/64/4/4 for K32/V64. Seven predictions after 160 synthetic input positions yield 166 active rows. Whole active rows and padding are checked before local cancellation and again after the successful public reconciliation. The two scalar controls check the same bytes under a substituted owner. The 78,617,600 active bytes checked count repeated reads. The largest single private backing was 24,903,680 bytes. Neither figure is a process peak.

Before acknowledgment, the cancelled creator still costs 33,280 rows, including the public pitch. Private chat stays attached for another 512 rows or 22.5 / 23.75 MiB. A simulated settlement retires only A's debit. The fixture refuses all fresh B grants. Even after a separate chat detach, a surviving plane reference keeps storage alive. The last reference disappears at teardown with 512 private rows **still owed**. No weak reference, release callback or public unmap authorizes a private credit.

## Serial owner contract

Use both `OS_PROJECT_CREATOR_ROLLBACK=1` and `OS_PROJECT_CREATOR_OWNER=1` in the disposable test. The existing source and C ABI are untouched. The helper is for the single scenario above. Never use the test authority in a reader.

1. One trusted owner retains one `custody::History` per bridge for its whole lifetime. Bind each real, verified A and child consume via `issue` inside the existing conditional debit. Return no debit on failure. The issued handles must remain private. Resolve the actual prompt, route, lease, current owner, scope and capacity by the original independent authority. Re-reading client IDs or gate totals cannot grant permission.
2. At the real pre-publication boundary, a native adapter would need a fresh immutable holder retaining the slot's actual evaluated tensors. Make one owning control block per history. Each `Presented` plane must alias that block through a stable address guaranteed by its owner. Re-observe all 240 actual planes and the two issuance handles from the current branch for each check. Never resubmit the original description blindly. Bracket the unchanged `osc_live_publish` with `prepare` and `committed`, the latter after installing the actual branch. The fixture calls this path through the pinned Gate. A mismatch after publication quarantines the reader and preserves debits.
3. Only the original creator's matching signal accepts a local cancellation, once. The CPU test signals from another thread and joins before unwind. The host keeps revocation, lease checks, settlement and branch mutation serialized. Call `abortCreator` once for that exact flight in place of the ordinary abort. It executes the real gate abort. A raw abort cannot create a cancellation receipt. On a missing or ambiguous transition stop the bridge and preserve all outstanding charges for trusted cleanup. Never retry an attempted operation to manufacture a receipt.
4. A separate uncancelled owner presents progress on the original lane. Its protected `retainedAfterCancellation` uses `retained<RetainedChatReceipt>`. Before any payment require `beforeAck` inside the existing protected reconciliation, with the actual transition, proof and proposed next ledger. The helper cannot create the proof or pay. The host must separately reconcile all private, transient and scratch debits. Hold without side effects when those proofs are absent. Check `settled` only after the gate accepts the exact acknowledgment.
5. Explicit chat removal uses `detach` with the original identity. The host must require `permitsDetach` as the final condition of its existing `mayDetach` approval. Only the synchronous call on that owner opens this check. After successful detach, remove the host branch and retain its outstanding ledger charge until an independent private drain is proven. Any failed check or ambiguous return is terminal for that reader.

The portable holder really owns the allocation and keeps the original grant controls alive. Aliasing shared pointers alone cannot prove that an arbitrary external pointer belongs to a holder, that MLX cannot relocate it or that private bytes cannot change in place. Those are prerequisites for a trusted native adapter. The test supplies that connection using an owned CPU allocation. No Swift holder, live issuer, simultaneous device race, private allocator drain, end-to-end token parity or scratch bound has been proved. A future trial must first establish those native ownership guarantees, then compare fresh private IDs and active digests before and after cancellation and challenge stale and denied paths. The public and private release proofs must remain independent.
