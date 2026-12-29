# Edited-tail admission cross-check

**Hold.** This CPU prototype cannot authorize a launch or a release. It uses synthetic IDs, charge bounds and process memory samples. A partial K32 control provides no credit.

## Reproduce

Run from this directory using only Python's standard library.

~~~sh
python3 -I -B -S binding.py
python3 -I -B -S counterexamples.py
python3 -I -B -S test_review.py
~~~

[The dry transformation](binding.py) pins the previous edited-tail renderer, its generated slice and the reviewed AdmissionMetrics and MemoryEnvelope source bytes. It changes strings in RAM only. When run from `Research/EditedAdmission`, it uses `Research/EditedTail` with a repository-relative root. The relocation test normalizes only that line. Other source changes fail the hash check.

| Slice | SHA-256 |
| --- | --- |
| EditedTail | `16a38fca03e2a76dc13fb8dc8da8f6c65c07a20ed11b41c9278ec245d2e9749e` |
| Numeric proposal | `98b7244657cc8eb55d8b408d456ba6fe2359cb4f6da7ee13b8e2ce15b6fbece9` |

The old comparator's input equality predicate ignores `edited_pitch` and `other_kv` when applied to an extended input. It expects the foreground scratch reservation to disappear during chat. The proposed numeric comparator checks both inputs, reconciles other KV, proposed allocation and full future KV with disjoint charge classes, and retains positive protected scratch. KV is included once by the edited planner. The C++ estimate returns Defer and the C run bit is always zero. This is a source comparison only. No compiler, native engine, archive or credential is involved.

## Ownership and timing of decisions

[review.py](review.py) provides `review(spec, rows)`. [counterexamples.py](counterexamples.py) provides `panel()` as the exact synthetic schema. The host would have to authenticate the opaque device, profile, checkpoint and scope bindings, generation, plan, physical allocation IDs, phase-specific bounds, and remaining authority independently. The checker cannot do that from receipts. New charge IDs must be canonical, never raw addresses. Every measurement and charge uses bytes. Time fields use one monotonic nanosecond clock.

Each row is a **pre-debit** observation under a new ledger revision with matching live and bound keys, inputs, expiry and ceiling. The same request and reservation identify both A phases. All simultaneous phases include the protected 2,560-row future KV bank including page slack (122.5 MiB) and a distinct future foreground scratch bound.

| Phase | Backing observed before the current debit | Compact KV with no other KV, MiB |
| --- | --- | ---: |
| Restore | None | 882.50 |
| A | Fitted public mapping | 1,651.25 |
| Chat | Mapping and A paused after 2,044 private rows | 1,773.75 |
| Resume A | Mapping, original A and committed ticket | 1,773.75 |
| B | Mapping, committed A and ticket | 2,542.50 |
| Attempted replacement | All four live owners | 3,311.25 |

The **resume** row is a new requirement. The current reader does not emit it. Reconcile after child completion and before the next A writes. Reprice A's scratch with the ticket still held. A's incoming reservation is the previously paused bank, counted once. Its physical identity must remain stable absent separate retirement evidence. The deliberate replacement refusal keeps both committed agents and the ticket. Requests cannot continue after a deficit.

For each backed bank, `planes` lists canonical owner ID, logical bytes, page-rounded wrapper and backing bytes in native order. The map uses one record. Private banks need all 240 records. Every private backing may cost up to one page over the wrapper. Even a single oversized plane fails if another plane compensates. The independent `ownedBytes` total includes observed paused storage, unlike committed-only usage. Retain the upper charge even when an owner is smaller. A direct native owner and disjoint-range proof remains necessary. This prototype rejects a changed donor or shrinking outstanding charge because it has no physical release witness.

The total is the edited KV debit plus disjoint model, fixed, other, paused, future foreground and additional route scratch. Paused, foreground and route scratch each need their own budget. The pre-debit process sample must fit without consuming unspent future, incoming or additional route space. The resumed A bank already exists. A lifetime peak can precede the present call, must be monotone and must stay within the effective ceiling, capped at 12 GiB minus one byte. Neither the sample nor the peak supplies a missing upper bound. Physical occupancy and charged storage are different quantities.

## Synthetic falsifiers

* One stock and one compact bank require 2,561.25 MiB. With both compact, adding 18,350,080 other KV bytes reaches the exact 2,560 MiB ceiling. One more byte defers B.
* With model, fixed, other and future scratch totaling 9,664 MiB, a 786.25 MiB chat route and 64 MiB paused scratch put the complete sum at exactly 12 GiB. Dropping the protected 128 MiB of future scratch would mask the one-byte overrun.
* With the same baseline, A's 850.25 MiB route fits initially. The nested call with 32 MiB route scratch and 64 MiB paused scratch also fits. Resuming the same A route while keeping the child reaches exactly 12 GiB. Both prior checks alone miss this deficit. One byte less fits arithmetically.

The adapter raises `ValueError` for missing, stale, contradictory or incomplete records. A legitimate deficit returns `defer` with its phase. Reaching the mandatory final KV refusal returns `expected-replacement-refusal`. Every result has `live=False`, `run=False` and zero release credit. Neither case verifies quality or unlocks the unfinished K32 archive, allocation and device prerequisites.
