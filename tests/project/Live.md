# Private live submission pilot

The `live` research build enables `OS_PROJECT_LIVE` alongside the combined
probe. The ordinary reader, application, published interfaces and combined
command line need no new settings. The new CLI accepts only the pinned
synthetic 8K workload. The handoff implementation in `LiveInbox.swift`
has no dependency on those inputs, MLX, the decoder or the replay driver.

## Model-free checks

Run in the worktree root with Swift 6 and Python 3.

```sh
mkdir -p .build/live-logic/modules
cat Research/ProjectSession/LiveInbox.swift tests/project/LiveInboxTests.swift |
  swift -swift-version 6 -module-cache-path "$PWD/.build/live-logic/modules" -DOS_PROJECT_LIVE -
python3 -I -B -S tests/project/check_live_test.py
```

These exercise wrong-owner and stale grants, queue saturation, cancellation,
consumer failure, early stop, 8K/32K fresh and matched boundaries, 200 races
between publication and cancellation or revocation, and 200 between final
poll and submission. The Python suite uses invented IDs and clock events,
then corrupts traces to check rejection. The CPU tests cannot establish
native output parity or latency.

## Host contract

The trusted host first checks the checkpoint lease and authenticates three
distinct principals. It alone retains the reader, inbox, grants, state
audits and trusted observation hooks. The byte-exact principal strings are
test identifiers. They do not authenticate users. A bound reader requires
the issued capability for each slot. The host pins the exact permitted
public IDs and refuses sharing when they differ or fail to end at a
balanced boundary. Background jobs may choose private processing instead.
The foreground can use only an unshared private prompt of 1–2048 IDs
and a limit of 1–256. The sender has no access to a background history.

The host prepares a direct turn, gives its owner a receipt and runs it
on the reader's single lane. A separate producer can submit through a
`LiveSender` while the host is occupied. Admission opens after the real
KV preflight with the ordinary 2560 MiB limit and 112.5 MiB chat reserve.
The foreground preflight charges the held mappings, private histories and
the full reservation for the paused operation. There is one waiting
position and at most one pickup per background job. A cancelled pending
ticket frees the waiting position. A queued ticket is claimed at the next
eligible poll or explicitly resolved when its outer job exits.

- Invalid submissions and revoked grants are denied. A busy, consumed
  or closed service window and insufficient KV capacity return deferred.
  Deferred jobs require a new submission. An idle authorized foreground
  request can also run directly through the host.
- The receipt reports queued, running or a terminal disposition. It allows
  explicit cancellation and consumer failure. Receipt delivery, cancellation,
  grant revocation and cache publication are ordered by the same lock.
  Revocation hides further token reads. It cannot retract already delivered
  data. Only the inference lane manipulates MLX or committed branches.
- A throw from the token observer ends that job as failed. The decoder
  drains before a private failure or cancellation returns to the outer
  lane. Checkpoint, task and device failures can abort the lane. The test
  observer runs synchronously and must return promptly.
- Polls follow the evaluated incoming K/V dependency of each of 39 later
  blocks and a GPU stream synchronization. A request arriving during
  native decoding waits until generation returns and drains. This pilot
  has no mid-decode interruption or hard latency guarantee. The queue
  bounds accepted tickets, with no fairness guarantee across retries.

## Locked run and replay

Use the existing private queue controller, pinned Xcode Release objects,
checkpoint and combined fixture directory. Keep raw outputs private. The
two queue flags are assertions supplied by the controller. Setting them
does not acquire the device lock.

```sh
bash scripts/project/build.sh "$XCODE" live live
OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OSCILLA_MODEL_DIR="$MODEL" \
  .build/project/live/project-probe "$FIXTURES" 8192 live pilot-01 contract > "$TRACE"
python3 -I -B -S tests/project/check_live.py "$TRACE" --run pilot-01 \
  --refs ../project-cycle2/.build/second/c-smoke-8192-01
```

An optional `OS_PROJECT_COMBINED_ACK=1` emits a final ASCII `ready`
line after all nine JSON records and revocation. A collector may reply
with `x` or EOF within five seconds. Add `--ack` to the checker only
when the trace includes this line. Do not set archive or timing-only
options. The checker pins the three isolated forced-64 controls by file
hash. It validates every delivered prefix, committed active-cache digest,
all-slot before/after audit, real admission figures, external actions,
times, limits and terminal states. The application owner must separately
record the exact build and ensure the probe exits successfully.

| Phase | Background | Private request |
|---|---|---|
| seed | A creates the 6144-row mapping | served |
| cancel_foreground | B served | cancelled after 4 IDs |
| consumer_error | A served | observer throws after 4 IDs |
| cancel_paused | B cancelled before emitting | served |
| revoke_background | A denied after 4 IDs | served |
| revoke_before_publish | B denied at the final 8-ID gate | served |
| revoke_foreground | A served | denied after 4 IDs |
| retry | B served, request submitted after ID 4 | served after B's ID 64 |
| close | A denied before emitting | denied after 4 IDs |

Each attempt except retry submits immediately after the first empty
layer poll. A full-queue duplicate and a second request after pickup
must both defer. The host also checks re-entry using a stale grant.
The child and parent share no private KV. The parent can be cancelled
while a separately authorized child completes. Final closure invalidates
all client grants, leaves committed state available for the trusted audit
and finishes with explicit reader forget.

All `*_ns` event fields are absolute monotonic uptime nanoseconds.
`clock_ns` precedes preparation, `end_ns` at row level follows reader
return and `audited_ns` follows integrity and stale-access checks. Job
`received_ns` records submission under the mutex, `begin_ns` records
pickup and `token_times_ns` records each delivered ID. Job `gate_ns`
records the final publication check when reached. Job `end_ns` is the
terminal state transition and may precede `return_ns` while draining.
`resume_ns` follows the child's return and stream synchronization.
Submission, cancellation and revocation run on separate threads under
deterministic rendezvous. Their times and the digest work are included.
These traces demonstrate ordering and parity only. Peak MLX allocator
bytes, planner bytes and a process footprint are different measurements.
