# Single-donor Qwen worker

**Hold this legacy worker.** Its paired path uses Orchard for a private
Willow request. The reviewer's isolation flag cannot establish ownership.
Do not use this entry or its verdict to run or accept a comparison.
[SeparateReaders](../SeparateReaders/README.md) documents the refused
alternative. Preserve these bytes as the historical source for offline
composition. No prior result counts as an isolated live pair.

This experimental entry replaces only the serial probe entry point in an
isolated build. No application or standard reader changes. Run
`python3 -I -B -S test_worker.py` for four offline checks and
`swiftc -frontend -parse PrefixWorker.swift` for syntax.

The hypothesis is that an already authorized 6,144-row donor reduces
arrival-to-answer time for B without losing background progress or chat
quality. Use independent processes on the matched AC device. Pass the
fixture root and integer slot. The worker emits a ready line, waits for G,
then emits one result and waits for A while retaining the reader. Only the
existing exclusive supervisor may release either barrier after observation.
The host must bound both waits and enforce load, power, swap, process and
memory guards. Preserve all failures and timeouts.

| Slot | Request | Expected match |
|---|---|---:|
| 0, 3 | 8K B with lookup disabled | 0 |
| 1, 2 | 8K B with automatic native matching | 6,144 |
| 4 | 8K edit_before, fresh | 0 |
| 5, 6 | 8K and 32K foreign_scope, fresh Willow leases | 0 |
| 7 | B cancelled after four predictions, then retry with chat | 6,144 on retry |

The first four arms each prepare baseline, retire only its private slot,
then audit the sealed prefix before and after B. The SHA covers 120 ordered
chunk/layer exports. No KV record is persisted. All four pass the same
public cap. With reuse enabled, ProjectReader calls osc_project_match on
the actual scope, token IDs, width and sealed mapping. A mismatch truncates
the usable rows to the preceding whole chunk. No hit length is supplied.
Disabled lookup skips the matcher and uses no prefix view. ProjectUsage
supplies observed consumed rows, selected bytes and allocated capacities.
The same 128-ID private chat becomes due at 250 ms in both modes. Both
use the first eligible chunk boundary. With a hit the sole boundary is
8,191, so chat can still be late. FIFO anchors 10 and 12 also include A.
They are historical correctness controls only.

All worker clocks use uptime nanoseconds. Keep setup, donor generation,
export audit, arrival-to-first-visible, inclusive stop, synchronous return
and final audit separate. Return includes the inline digest. Track physical
footprint, resident and MLX peaks separately. Full KV reservations including
donor and protected ticket are 802,160,640 and 519,045,120 bytes. Use
`review.prepare` with the registered tokenizer and `review.review` with
independent observations. It runs the original scorer. Store raw results
privately before review. Keep failed answers for fresh controls. Require
first-four parity with solo controls and apply PrefixComparison.collect
to the reviewed batch. Reject the first failed gate. Never infer p95,
cancellation qualification or fresh-read speed from these four requests.

Four CPU tests passed with synthetic envelopes and digit decoding, including
FIFO ID and state replay, four-prediction cancellation, negative fresh
scores, mutated accounting and missing samples. Lightweight Swift type
checking used the lease and storage code with stubbed reader bodies.
No complete build, queue use or device result. The 32K edited and A
failures and the earlier background timing regressions remain open.
