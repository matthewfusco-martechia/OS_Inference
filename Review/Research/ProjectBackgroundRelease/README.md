# Releasing finished agents while keeping private chat

The [ordering study](../ProjectCompatibleOrder/README.md) charges an existing 22.5 MiB chat while a completed pair releases its background memory. The combined reader can reset one agent and leave the public mapping in place, or reset the entire reader and lose chat. Neither operation implements that transition.

[Release.swift](Release.swift) adds an isolated, opt-in operation for a trusted host that owns the serial reader. No application, existing reader, or default dispatch changes. The host must serialize the entire approval and release call with changes to ownership, cancellation and permissions. A host that cannot make this guarantee cannot use the experiment.

1. A host authenticates the active checkpoint and byte-exact owner through the existing authorization. It records a fresh grant, batch and nonzero request identities for the finished slots. The host must verify that those requests actually own any mapping. A slot number or identifier never grants permission.
2. Under the normal execution lock, the reader holds an opaque ticket for this precise state. Any subsequent publication, reset, restore or change to a private chat invalidates it, even if the replacement has identical contents. The ticket retains an identity object and labels only. It owns no model data.
3. A separate release call requires the same scope, ticket and batch. The host must approve dropping the full background state. The reader checks authorization and task cancellation again before mutating any slots. It drops slots 0 and 1 and the mapping. Slot 2 must be absent or independent of that mapping. A bound live inbox fails closed through the original entry check.

An ordinary authorization cannot opt in implicitly. A current batch comes from an independently verified host ledger. The receipt cannot prove which caller controls a slot, whether the host has current permission, or whether output was delivered. It must never authorize an automatic eviction. The existing combined interruption entry point requires an empty reader and cannot immediately be used again with retained chat. An ordinary authorized generation can test a new seed separately.

## Tests and reproducibility

The [Swift results](results.json) cover three reader revisions using the actual execution lock, grant protocol, reset and revocation methods and the new release code. The host substitutes small objects for cache contents. Weak references check lifetime across a successful release. Cases include stale tickets, reassignment, wrong grant, another reader, byte-different owner names, nested attempts, real task cancellation, revocation, a private-only retry and a denied live inbox. These checks establish behavior of a synchronous transition. They do not measure device memory, model output, concurrency or wait time.

Use a research branch checkout of the indicated engine revision and a Swift 6 toolchain. In a public repository, start at the root and use the first two commands. In the private source workspace, start at the research root and omit the Review prefix.

~~~sh
D=Review/Research/ProjectBackgroundRelease
python3 -I -B -S "$D/test_check.py"
python3 -I -B -S "$D/check.py" --verify .
~~~

[The full combined module](typecheck.json) passed Swift type checking with the experiment disabled and enabled. The test reconstructs the reader in a temporary directory, verifies the source inventory and pinned dependency revisions, and uses the existing Release module interfaces. This step needs the matching private test checkout and Xcode products. It does not link or run inference.

~~~sh
D=Research/ProjectBackgroundRelease
python3 -I -B -S "$D/check.py" --verify ../project-combined ../project-warm-interactive ../project-reliable-interactive | cmp - "$D/results.json"
python3 -I -B -S "$D/typecheck.py" --combined ../project-combined --xcode "$XCODE" | cmp - "$D/typecheck.json"
~~~

Before considering integration, require a real 8K synthetic session with unchanged predictions and active cache for the retained chat, denied stale approvals, both completed branches absent, no reuse on a fresh seed, no unauthorized callbacks and the existing resource checks. A successful transition would still need a separate scheduling trial and a live-inbox design.
