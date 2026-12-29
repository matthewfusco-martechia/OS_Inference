# Distinct private turns with identical cache lengths

The [retained-chat experiment](../ProjectRetainedChat/README.md) used the same prompt twice, once with forced continuation. A stale cache truncated to the shorter length could look like a valid replacement. This follow-up requires two different early answers, identical input and output lengths, exact stored private histories and independent fresh cache comparisons.

The [synthetic pair](../ProjectDistinctChatCheck/fixtures.json) contains two 128-ID prompts. At zero-based positions 3 through 8 the private ticket is 128204 for T0 and 973695 for T1. The digit sets are disjoint. The other 122 IDs match, including a common 119-ID suffix. The stager verifies the entire fixture, both prompt hashes and the exact positions before embedding the inputs. No runtime path accepts arbitrary chat IDs.

## Isolated source

[stage.py](stage.py) reconstructs the frozen parent stage with SHA-256 `2cb44321e6ac441625f90bae527850910de90b6d643f5bc3d6368c55a3c00005`. The new binary adds only the `OS_PROJECT_DISTINCT_CHAT` define to the original build flags. The existing `retained-chat` command stays available. Only a [dedicated authority](DistinctGrant.swift) selects the new 134-row predicate. All other retained authorities still require 191 rows. With the flag disabled, the original admission, execution and entry points remain in force.

The host keeps the existing checkpoint lease, scope checks, release epoch and single-use continuation permit. T0 gets a single direct permission. In a loaded run T1 requires a separate unused replacement permission, the active batch, consent, the released state and the prescribed exact prompt. The host first attempts to obtain this permission for T0 and requires refusal. The two fresh processes each grant only their registered private prompt. Both synthetic prompts are checked against a foreign owner before service.

Each complete chat must deliver exactly six matching digits and stop naturally at ID 151643 or 151645. The visible answer is decoded and checked. The original 64-ID limit remains the admission ceiling. All slot-2 snapshots must match the entire authorized 135-ID history, including the unconsumed stop. The 134 active KV rows occupy a 512-row allocation of 22.5 MiB. The nested request charges both allocations and the paused 382.5 MiB background reservation for a total of 427.5 MiB. These are KV ledger quantities. They exclude model weights, temporary processing buffers and allocator overhead.

## Checks and staging

From the coordinator root, use the pinned combined source at `17f588fd5390862e688b91859d83eeaf2ef7096e`. The first command performs six Python checks in memory, covering the source delta, the protected fallback, changed fixtures, grants, cancellation, unchanged interruption body and the independent combined KV ledger. The stage command requires a new private output slot.

~~~sh
D=Research/ProjectDistinctChat
C=../project-combined
SLOT=.build/distinct-chat-01
python3 -I -B -S "$D/test_stage.py" --combined "$C" -v
python3 -I -B -S "$D/stage.py" --combined "$C" --out "$SLOT"
python3 -I -B -S "$D/stage.py" --combined "$C" --out "$SLOT" --check
~~~

The expected SHA-256 of `stage.json` is `686140e46a7ef37cada2e0fcff9e18d6ff7906c880733abd1a20150ea343c422`. The operator must confirm the prerequisite parent results before any supervised build or collection, using the same approved Release inputs and exclusive queue.

~~~sh
bash "$LOCK" /bin/bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$D/stage.py" --combined "$C" --out "$SLOT" --check
~~~

## Independent contract

Use [ProjectDistinctChatCheck](../ProjectDistinctChatCheck) to register, supervise and replay one process per profile. The child arguments are `project-probe FIXTURES 8192 distinct-chat PROFILE`. The original 22-case manifest, checkpoint identity, offline guards, sampling and final acknowledgment remain required. The [entry point](DistinctHost.swift) uses the standard one-event JSON and ready handshake.

| Profile | Required outcome |
| --- | --- |
| fresh-t0 | Empty reader serves only T0 |
| fresh-t1 | Empty reader serves only T1, with a distinct cache digest |
| layer | Retain T0, then replace it with T1 at the first synchronized layer |
| decode | Replace T0 after A drains at its eighth ID, then resume A |
| cancel-chat | Cancel T1 after four correct digits. T0 stays committed while both agents finish |
| cancel-agent | Commit T1, cancel A at ID 8 and omit B from the second pair |

Stop before loaded cases if either clean control fails or their digests match. Preserve existing receipts on failure. The host refuses unexpected natural replies with `distinct_reply` and mismatched private state with `distinct_state`. Other authorization and engine failures retain their original diagnostics. The independent checker must compare every loaded stream, committed digest and partial prefix against the correct fresh process. The host cannot read another process's result. The A and B natural controls remain pinned.

This is a synthetic, synchronous, unbound experiment. Source checks establish the staged program and ledger arithmetic only. Model output, memory residency and integration with a live sender require separate evidence.
