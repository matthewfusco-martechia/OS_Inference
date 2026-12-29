# Retiring a live inbox while keeping private chat

An empty queue cannot establish that the current grant owns an existing reply. Revoking and reissuing slot 2 can leave the grant holder's name, token IDs, cache contents and reader epoch unchanged. A separate producer can also hold a sender across two service windows. In the negative control the old sender enters the second window when the host reuses an idle inbox.

This CPU experiment composes the real Swift inbox and detached producer with the registered reader's execution lock, connection, reset, removal and authorization checks. [The release experiment](../ProjectBackgroundRelease/README.md) supplies the state epoch and owner checks. [Fixture.swift](Fixture.swift) substitutes an inert handle, three slot objects, a synthetic approval ledger and one-ID deliveries. The original unbound release still rejects a live connection.

## Transition

1. The [stager](check.py) adds three guarded insertions to an in-memory inbox copy. Every job has a distinct opaque stamp. The existing successful publication writes the stamp and publishing grant into a per-slot ledger under the same mutex as the cache mutation. Cancelled jobs cannot replace these entries.
2. The trusted host acknowledges A, B and the private chat in order. [Retirement.swift](Retirement.swift) requires all three receipts to match the current successful publications, a shared mapping for both agents, an independent chat, byte-exact scope and an active authorization. The ticket holds the reader epoch, batch labels and three stamps.
3. Under the reader lane, the host must approve the specific delivered batch and explicitly authorize retaining chat for the same principal. The successor has the same scope, principals, public IDs and limits, a different key and zero grants. Before exposing it, the old inbox rechecks the exact stamps, grant identities, idle state, closure and task cancellation together under its mutex. No owner callback runs under that mutex.
4. Successful retirement permanently closes the old inbox. No further operation can throw before the reader switches routes and drops both background slots and the mapping. The reader stays bound throughout. The host must issue fresh grants. Slot 2 remains private and cannot count as a new delivery.

The Swift fixture releases the delayed producer only after the next window opens. It checks that the old submission is denied before service, old receipts keep their terminal status and hide delivered tokens, a cancelled replacement preserves chat, and a new sender can publish. Other cases cover each grant revoked and reissued during authorization, a queued job, closure, foreign receipts, byte-different scope, replay, equal-content replacement, refused carry, cancellation during approval, revoked authority and final forget.

## Reproduction

Use Python 3.10 or later and, for the last command, a Swift 6 toolchain. The review files require a separate matching native source tree. The [sender checkout](../ProjectSenderDevice/README.md) at `3e5e94c5d85d592a03525638dedffca9dcb43831` supplies the four pinned files. The warm interactive checkout also has these exact bytes. Keep the sibling ProjectBackgroundRelease folder with this directory.

From the coordinator root use the commands below. For a public review package set `D=Review/Research/ProjectInboxRetirement` and point `S` at the same pinned native sources. The report alone is insufficient to rerun the fixture.

~~~sh
D=Research/ProjectInboxRetirement
S=../project-sender-device
python3 -I -B -S "$D/test_check.py" "$S"
python3 -I -B -S "$D/check.py" "$S"
python3 -I -B -S "$D/check.py" --run "$S"
~~~

Five Python checks cover deterministic staging, rejection of altered dependencies, the exact guarded additions, ambiguous anchors and ordering of the final commit. The second command reports a null result. Only the last command invokes Swift, with a disposable module cache. The staged Swift SHA-256 is `94a258555255ae1ebb5d57ec928303978e31aee677b73b2fe9d3e7da0e95f182`. A successful native result reads `PASS baseline-queued retired-denied fresh-served reissue-refused epoch-checked`.

## Limits

The host must authenticate principals, serialize lease changes through the reader lane, record actual delivery and route any later revocations to the current inbox. The experiment controls selected interleavings. It does not implement a general retry policy, exhaust races, or demonstrate application integration. Inert slots and a positive placeholder reservation exercise control flow only. There is no model execution, real memory admission, latency result or release qualification.

Closing the inbox prevents use of its old capabilities. Outstanding receipts and senders can still keep ID arrays resident. The trusted host's internal audit snapshot retains access, and data already delivered cannot be recalled. No secure erasure or process memory reduction is established.
