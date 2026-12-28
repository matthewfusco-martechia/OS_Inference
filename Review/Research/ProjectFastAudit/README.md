# Physical cache checks for the fresh K32/V64 transfer

This helper belongs to the isolated [ProjectFastK32](../ProjectFastK32)
build. Its only inputs are the four previously seen 32,704-ID cases
agent_a, agent_b, archive_logbook and archive_dictionary. The two project
files have a final LF. The archive lists use compact JSON without LF.
The host hashes the file and the helper checks the corresponding encoding
of the actual prompt IDs. A wrong digest or unexpected setup fails the run.

## Device protocol

Build once using ProjectFastK32/stage.py. Its manifest pins the original
[ActiveKV.swift](../ProjectActiveKV/ActiveKV.swift) and FastAudit.swift.
Use the registered collector's exclusive queue, offline environment,
checkpoint validation and fixed 64 predictions for each fresh process.

| Purpose | OS_FAST_K32 | OS_FAST_K32_AUDIT | active_kv in M5_K32 stderr |
| --- | --- | --- | --- |
| Cache reference | reference | 1 | physical audit |
| Cache transfer | native | 1 | physical audit |
| Timing reference | reference | 0 | null |
| Timing transfer | native | 0 | null |

Keep the same executable and linked dependencies for all four invocations.
Never count a physical audit in timing statistics. Begin verifies zero
reused rows, 33,792-row capacity, all 240 disjoint buffer extents and each
no-copy tensor view's dtype, shape, stride and address. It reads the active
prefix immediately before native generation. Finish runs after the
synchronous decoder drains and verifies that the physical buffers still
match. It rehashes the prefix and then hashes all active rows. The host
also checks the consumed-prefix cursor against the prompt plus generated
IDs. The last prediction has no cache row. The timed path skips all three
physical reads and returns no cache receipt.

Only digests and metadata leave this helper. The K-code, K-scale, K-bias,
V-code, V-scale and V-bias planes use 64, 8, 8, 64, 4 and 4 bytes per
head-row, respectively. Each layer has eight heads. The original
[audit format](../ProjectActiveKV/README.md) binds each head-major plane
to layer, role, widths, checkpoint, input digest and active row count.
Only logical rows enter the digest. Padding is excluded separately for
each head. The initial and final lengths are 32,704 and 32,767.

## Offline checks

Run from the worktree root with Python 3.10 or later.

    R=Research/ProjectFastAudit
    python3 -I -B -S "$R/replay_test.py" --swift
    python3 -I -B -S "$R/replay.py" agent_a reference.stderr native.stderr
    python3 -I -B -S "$R/replay.py" agent_a ref-time.stderr native-time.stderr --timed

The two replay inputs are complete individual stderr files from the named
case. For parsed cache objects use verify(record, prompt_sha256) and
require_pair(first, second, prompt_sha256). The default comparison checks
both reconstructed roots, the repeated prefix and all 480 plane digests.
The timed check requires two null audits and reports zero matched digests.
Both commands check the registered dispatch counts and reject extra output.

The optional Swift interpreter test substitutes CPU buffer and tensor
views for the two native imports only. A 68-row synthetic slab exercises
address changes, overlap, coefficient widths, padding, mutation and the
last active byte. Python independently reconstructs every plane digest.
Omit --swift for portable metadata-only tests.

Offline replay cannot derive the original plane bytes from a digest. It
also cannot establish binary identity, request order, prediction parity,
answer quality, peak memory or latency. Keep those checks in the separate
registered runner. These trials exercise no sharing, restore or chat.
