# Cancelling an unpublished creator after private chat commits

This opt-in CPU experiment addresses a blocked reader in [ProjectPrefixBridge](../ProjectPrefixBridge/README.md). A owns the pending mapping. When slot 2 publishes a nested private chat and A aborts, LiveAdmission retains the chat and identifies the transition by the **chat** serial. The unmodified registry rejects any child at close. Its bridge stops safely, leaving the reader unavailable to B. The control reproduces this for both physical row layouts.

## Reproduce

From the enclosing research checkout, use Python 3, a C++17 compiler and a writable temporary location in this directory. The portable test uses the reviewed research sources and the two public budget files. In a standalone Review copy, pass `--engine /absolute/path/to/Sources/OscillaEngine` if those files are elsewhere.

```sh
python3 -I -B -S Research/ProjectCreatorRollback/stage.py
python3 -I -B -S Research/ProjectCreatorRollback/check.py
```

Optional source check with the pinned sibling available, from the same working directory:

```sh
python3 -I -B -S Research/ProjectCreatorRollback/stage.py --combined ../project-combined
```

`stage.py` renders only in memory. `overlay()` returns four C++ files, with SHA-256 inventory `48b0d7f8a6502047f695d4627cf5b0af1ea7da5f48bd066b9f1ae5fdfb819925`. `sources(combined, layout)` first checks the original full PrefixBridge source inventory against its compiler receipt, then substitutes those four files. The resulting G64 and K32/V64 inventories are respectively `3bcb13f2cbf610995d62ff94f647239a6bf59164b76baf0820481124720a79e7` and `e687c22b25743144319f811a3b63e037f218661c318ab443c8e334139e488e9b`. These are source identities only. A separate build must set `OS_PROJECT_CREATOR_ROLLBACK=1` consistently across all C++ translation units using the bridge, alongside the original guarded PrefixBridge configuration. The default arm embeds the exact original files. There is no change to Swift, the C ABI, inference, admission formulas or host credential policy.

## Narrow contract for the serial owner

1. The original grant and physical planner admit an empty reader's slot-0 CREATE with 32,704 prompt tokens, a 30,660-row public candidate, and limit 64. The one nested slot-2 CHAT has 160 private prompt tokens and limit 64. It commits 1–64 IDs before A is locally cancelled. The test uses seven, giving 166 active rows. No part of the unpublished mapping is reusable.
2. Only the existing synchronous registry presentation from `progressPrefix` can present the real pending change. A private C++ passkey prevents an alternate caller from choosing this new close path. The witness remains bound to A and its actual mapping. The transition cursor names the immediately following committed child and the same ledger. The approval, reader, owner, epoch, exact backing, private prompt identity, input/output split and physical geometry must agree throughout.
3. The trusted serial owner must implement `retainedAfterCancellation()` using **independent** evidence of this local cancellation, its original creator and child issuances, and continuing authorization for that exact chat. Its default empty reply blocks the transition. A general abort, receiver error, prior occupied slot, replacement, cancelled child plus cancelled creator, expired lease or different owner cannot stand in for this evidence. Bind the receipt to current monotonic time and continue validating through acknowledgment. Serialize authorization changes with the progress call. Never produce this receipt from a client claim or by copying the pending transition. A global revoke stops the reader.
4. Keep all debits until actual drain and separate reconciliation. Poll with the original cursor after the reader operation returns. Only one successful take can prove the mapping retired after both view tokens disappear and unmap succeeds. Host reconciliation needs a **separate** call using the proof cursor. Withhold acknowledgment without side effects while other resources are unproved. An ambiguous nonempty acknowledgment, owner loss or callback failure leaves the transition quarantined. Never replay a generation, payment or failed request. A stale cursor cannot move the current transition.
5. A clear result allows a fresh admission attempt only. B must have a separate authorized prompt and private suffix, fresh request, new mapping and tail, zero reuse and current ledger. B admission still needs independent non-KV and scratch bounds. B's later background release must preserve the original private slot. Its chat release is separate.

## Exact KV charges

| Point in the test | Charged or projected rows | G64 MiB | K32/V64 MiB |
|---|---:|---:|---:|
| A pending after cancellation | 33,280 | 1,462.5 | 1,543.75 |
| Chat still attached | 512 | 22.5 | 23.75 |
| Total retained debit until acknowledgment | 33,792 | 1,485 | 1,567.5 |
| Public mapping within A, witnessed once | 30,720 | 1,350 | 1,425 |
| Hypothetical private fallback before proof | 69,120 | 3,037.5 | 3,206.25 |
| Same fallback projection after proof | 38,400 | 1,687.5 | 1,781.25 |
| Fresh B CREATE after separate acknowledgment | 36,352 | 1,597.5 | 1,686.25 |

Rows cost 46,080 or 48,640 bytes. The 2,560 MiB ceiling blocks the first fallback projection. The second still has unknown total capacity. Both projections include the attached chat, 2,560 other pending rows, a full private 32,768-row fallback and a protected 2,560-row foreground reserve. The first additionally includes the mapping. The 2,560 other rows are already part of A's debit. Neither projection releases that debit or proves scratch free. B's CREATE charges 512 held rows, 30,720 candidate rows, 2,560 rows covering the new tail or temporary allocation, and a 2,560-row reserve.

## CPU results and physical prerequisites

`check.py` builds only the small portable units and generated fixture in a disposable directory. Its input inventory is `8e3dfc2f952b78c9664bc15240b996db20a21a2080c9d210809c4283202909d7`. The private passkey must fail external construction. The control made 158 assertions, stopped both blocked paths and issued no B. The guarded test made 2,849 assertions. It deferred B 16 times before acknowledgment, withheld four acknowledgments, then completed four independent B cases across both row layouts and both simulated callback orders. Eight additional fresh B requests were refused or deferred after acknowledgment. The suite deliberately stopped 46 unsafe cases, counting 38 unclaimed observations and two injected callback failures. Both arms preserved the ordinary successful A path after chat cancellation. All 4 control and 64 guarded one-page test mappings were unmapped, with no unresolved witnesses.

The test covers local cancellation before a ticket check and withdrawal observed during a ticket check. In a future integration use a noncancelled, separately authorized owner task to call `progressPrefix` on the same serial reader after A exits. The Swift method checks task cancellation before entering the bridge. Never clear A's cancellation or retry A to obtain a progress receipt.

This proves control flow with synthetic authority and one-page mappings. It does not measure device memory or prove a real grant, callback schedule, thread race, token outcome, model quality, Swift lifetime, or latency gain. No release or live admission is enabled.

Before a separate physical trial, independently verify the prerequisite PrefixDevice and PrefixJoint evidence for both layouts, review the actual authority and scratch accounting, and typecheck the guarded owner against the exact source inventory. Require a fresh, width-matched A, B and private chat control. In the loaded case commit the private answer, locally cancel A before it resumes, hold a real alias through a refused B, verify one drain and separate acknowledgment, then run an independently authorized B with zero reuse. Compare every output ID and active digest, including unchanged private chat before and after B and background release. Require no further A callbacks, no stale grant or swapped backing, both finalizer orders, continued deferral when evidence is missing, ordinary KV ceiling, process peak below 12 GiB and no swap. Stop on any mismatch. The CPU owner and its hypothetical bounds must never be used in a device build.
