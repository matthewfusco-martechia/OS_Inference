# Exclusive layer turnover on CPU

This demonstration tests the release condition in [ProjectReservationTransition](../ProjectReservationTransition/README.md) for one tight G64 result and one continuation adding 512 prompt IDs, including the prior reply. It compares byte payloads owned by C++ on CPU. No model, accelerator, routing decision or live permit is involved.

From the review root, run

```sh
python3 -I -B -S Research/ProjectLayerTurnover/check.py
```

Pass `--engine /path/to/Sources/OscillaEngine` if those sources are separate. The script verifies dependency hashes, extracts only the two existing synthetic fixture definitions from the pinned transition test, builds a temporary C++17 test with thread support, runs it and removes the temporary directory. It uses the unchanged budget, envelope, cold comparison and transition code. The CPU run passed 628 assertions, plus independent geometry and per-step checks in Python.

## What was measured

Each old and new bank has 40 layers of six independently allocated planes with eight heads. Widths are 64, 4, 4 bytes per head-row for keys and again for values. Only the row counts are reduced, by 512. The fixture allocates a separate 230,400-byte sentinel for protected chat and checks it through retirement. The counters track allocated payloads, excluding object, alignment and allocator overhead.

| Initial IDs | Old → new pitch at full size | Active bytes actually compared | Peak CPU payload | Full atomic overlap | Full serial peak | Full final |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 8,704 → 10,240 | 737,280 B | 1,171,584 B | 945 MiB | 572.0625 MiB | 562.5 MiB |
| 32,704 | 32,768 → 34,304 | 2,903,040 B | 3,391,488 B | 3,060 MiB | 1,656 MiB | 1,620 MiB |

All full-size numbers are arithmetic. They include a 112.5 MiB chat reservation exactly once. At the 2,560 MiB KV ceiling, full overlap exceeds the long-case cap by 500 MiB. For serial migration the peak is the grown bank plus one old layer plus chat. One byte below that peak defers before any new allocation. Physical residency, transfer latency, scratch and chat responsiveness remain unknown.

The independent replay checks every head interval and plane extent for 8,255 and 32,767 active rows at both full pitches. It compares all 40 before, overlap and after counts per case with the scaled physical observations. The CPU test copies and compares **all** bytes in its smaller 16- or 63-row active sample, including a pattern for the last logical active row. It poisons old padding and checks for zero new padding. It does not copy every full-size row.

## Failure boundary

- An existing reader blocks migration before consuming the attempt. The mover holds an exclusive lane through copy, teardown and final publication. Racing readers and a second mover get busy. A separate control mutex serializes cancellation or revocation against old-layer release and final publication. Readers recheck revocation before reporting.
- All pointer access stays inside the fixture. Each layer must have a single owning reference per plane, then all six weak references must expire before the ledger acknowledges release. A deliberately retained alias of just one plane stops the migration. The whole layer stays charged until its last alias drops and retirement is explicitly retried.
- Allocation failure after three planes, one corrupt active byte, a dirty padding byte and the retained alias are injected at layers 0, 19 and 39. Deterministic thread barriers exercise cancellation and revocation before the first surrender, mid-move and immediately before publication. Wrong owner, lease, generation, time, consent or prefix verification cannot start a move.
- Before any surrender, failure or cancellation preserves the validated old bank. Revocation always denies access. After any surrender, failure or cancellation invalidates the bank, even after all copies. A fresh request would have to pay to recompute it. No partially migrated bank is returned and the spent continuation cannot be retried.

## Next decision

Require explicit acceptance of losing the old result on late failure before considering a backend experiment. That backend must prove sole ownership of each allocation across views, pending commands and allocator caches, and must provide a real completion fence and byte receipts before taking release credit. The synchronous CPU ownership proof, fixed synthetic grants and fictitious non-KV costs cannot establish those conditions. If the old result must survive, charge full overlap or defer.
