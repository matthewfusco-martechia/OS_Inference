# Host registry for one witnessed prefix per serial reader

Reproduce from the review root with Python 3, a C++17 compiler, POSIX anonymous pages and threads.

    python3 -I -B -S Research/ProjectPrefixRegistry/check.py

An optional --engine PATH points to Sources/OscillaEngine. The runner verifies its input files, builds in a disposable directory here and uses no device, decoder or model. On the development CPU it passed 553 assertions and released 14 test pages.

## Boundary and integration

[PrefixRegistry.h](PrefixRegistry.h) is an in-process C++ host component. The host must already own the reader, grant checks, physical reservation ledger and source identity. No method supplies permission to run, an estimate of scratch, a device reservation, or a settlement acknowledgment.

1. Derive the trusted owner from SettlementSource. Construct the [live gate](../ProjectLiveAdmission/LiveAdmission.h) and one Registry with that same owner and its initial empty snapshot. Bind the gate as usual. The owner and gate must outlive the registry and all concurrent calls. Reader, backing and generation identities must never be recycled.
2. On the device owner's serial lane, after an authenticated CREATE begins and before mapping, call open with the current snapshot. The registry verifies the active ticket, inventory, layout and byte charge through [width::inspect](../ProjectWidthAdmission/WidthAdmission.cpp). It ignores all scratch estimates and requires a KV-only result. Pass the exact returned witness.get() and key to osc_prefix_create_observed. A second watch with identical fields does not observe the same allocation. Abort on registration failure. The existing Swift witness constructor creates its own watch. A future Swift owner needs an explicit shared-lifetime adapter using the registry's watch in place of that constructor.
3. Before each new outer begin with outstanding work, call registry.present() on the serial owner lane. It arms a thread-local frame and immediately enters Gate::settle. A live CREATE can have the same pending bytes as an aborted CREATE. The real gate refuses to enter the callback during active work. A direct call through the base Authority vtable cannot construct a notice, even with the genuine pending reference. Bare Gate::settle and the implicit check inside begin cannot deliver independent payment either. Nested and cross-thread entry are refused.
4. Only the owner's synchronous void onRetirement callback may call close with its borrowed Notice and the current ledger. Never retain the notice. This presentation returns false. Waiting or quarantined attempts cannot call the owner's payment handler. After collection, a separate presentation may ask onSettlement for independent acknowledgment. The same path permits independent setup and private replacements while the public mapping remains attached. Supply an empty Ack without changing the owner ledger whenever any proof is missing. Keep authority and presenter calls serialized and non-reentrant.
5. The supported closures are an isolated detach after the previous work has already settled, or an unpublished CREATE rollback with no child transition. A and B may own tails of the same public prefix. A retained private chat must be unchanged. A mixed detach with an unsettled replacement or a nested cancellation cannot produce a window. Keep all charges on any rejection.
6. Under the host's current identity and ledger call collect with the exact window, retrying only Waiting. The one winning Retired result transfers the mapping amount once inside this registry. The original gate still holds its entire pending transition. A copied result is never a second credit. Keep independent evidence for all remaining charges, including private buffers and scratch, before the host attempts a separate settlement. A later create requires a new successful gate begin, newer ledger, serial and fresh backing IDs.
7. cancel stops **tracking**. It differs from aborting a native request, which can still yield a valid rollback witness. Call cancel before closing the reader, changing generation or amending an outstanding transition without proof. Serialize those changes with the ledger and supply fresh trusted identity and ledger values to each operation. Concurrent collect and cancel calls on one registry are ordered under its mutex. Cancellation first permanently quarantines the attempt. A later cancellation after retirement returns Duplicate. Failed, ambiguous or already-consumed native evidence also quarantines the attempt. An incomplete callback stays Waiting until resolved or cancelled. No timeout, destructor, rejected window or process restart refunds anything.

## Explicit independent fallback

fallback recomputes one hypothetical unshared 32,704-token request with 64 outputs on the same layout, retaining the 2,560-row private chat reserve. It calls the actual stock or source-pinned K32 budget. All unretired detached balances remain in flight and any attached chat stays held exactly once. An unsupported or stale window gives Invalid. A one-byte deficit gives KVShort. A fit gives Unknown because model, scratch, other reservations and physical headroom remain unproved. This component cannot change precision or select or start a fallback.

For A and B each using 30,660 public rows and a 512-row private chat, the physical public pitch is 30,720. The two agent tails each occupy 2,560 rows. The unshared fallback needs 32,768 rows plus the reserve. Only the public mapping can be subtracted.

| Layout | Full fallback KV before (MiB) | Prefix retired (MiB) | Old private KV still charged (MiB) | Full fallback KV after (MiB) |
| --- | ---: | ---: | ---: | ---: |
| G64 | 3,150 | 1,350 | 247.5 | 1,800 |
| K32/V64 | 3,325 | 1,425 | 261.25 | 1,900 |

These are exact arithmetic examples. Each MiB is 1,048,576 bytes. No resident-memory or latency measurement was made.

## What the tests exercise

The test links the unchanged C++ gate, admission metrics, memory envelope, width planner, both project budgets and [prefix witness](../ProjectPrefixDrain/PrefixDrain.cpp). It adapts only the pinned CPU fixture's synthetic authority to receive a noncopyable settlement notice. Its independent synthetic Acks allow repeated A→B and B→A histories, private replacement, a paused foreground request, release preserving chat, and full owner release. While examining a witness the fixture withholds every Ack and checks that an unresolved transition blocks the next request. Coverage includes stale identities and layouts, lost authority, duplicate binding, foreign gate, inactive ticket, failed wrapper, another consumer taking the witness, a stuck callback, rollback, quarantine, eight concurrent collectors and a cancellation race.

SmallUnmap.h intercepts only the witness translation unit's unmap for these CPU tests. It checks the original logical allocation length and backing address, then unmaps a single real test page. This keeps resource use small. The separate ProjectPrefixDrain CPU test covers physical allocation and exact-size unmap of the original small prefix. The registry test supplies simulated native callbacks and synthetic grants. Neither test attests live scratch, private retirement, Swift integration, Metal completion, or persistent exactly-once accounting across hosts.
