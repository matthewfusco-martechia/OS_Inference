# Revoking a result after a private prefix read

**Keep private data and derived results with their owner when receiver custody is unknown.** A requester's acknowledgment of withdrawal left a result in a pipe in four of seven forced schedules. The requester could see the result after acknowledging withdrawal, even though it discarded it. A second experiment shows when an owner can account for delivery and how an untracked copy defeats that accounting.

These are synthetic experiments. Neither changes inference or authorizes a live [prefix comparison](../PrefixComparison/README.md). No application data, model or actual access grant was used.

## What changed

The [earlier pipe test](../ReadRevocation/README.md) exposed a raw marker. Here an owner creates 32 random high-bit bytes in memory after starting a separate requester. The only supported operation computes one parity bit. The requester receives a one-use handle, protocol markers and at most one result digit. There is no data path parameter or user-supplied computation. The tests inspect the frames and use an exclusive, synced reservation for each trial. They check replay with a second process, a changed identifier and stale scope versions.

The control should accept one result. After withdrawal the requester should see no result following acknowledgment. A refused or discarded result counts as visible if the requester already read it. These forced orderings establish possibility. Their counts do not estimate incidence in normal operation.

| Withdrawal in the process experiment | Schedules | Sent | Visible after acknowledgment | Accepted |
|---|---:|---:|---:|---:|
| None | 1 | 1 | 0 | 1 |
| Before the final validation | 2 | 0 | 0 | 0 |
| During a commitment already checked | 2 | 2 | 2 | 0 |
| After a result entered the pipe | 2 | 2 | 2 | 0 |

The two contested writes were admitted before the request and committed before the revoker acquired the same lock. No further write committed after invalidation took effect. The requester acknowledged the control message while the result pipe was still unread. Every queued result remained available. [Process observations](pipe.json) retain the event sequences. Both processes ran under one account. A restart with the original reservation still available refused reuse. Storage rollback and hostile process isolation remain open.

## A stricter acknowledgment

The second test uses an explicit single-threaded state model. The owner sends a constant readiness signal and withholds the result until a pull. The owner checks both scope versions, outstanding withdrawal, cancellation, trust and prior use. It only confirms withdrawal when an independent observer accounts for every emitted byte. The queue and receiver buffer must be empty, and each delivered byte must have a recorded disposition. A missing observer, false peer assertion, stalled receiver or interrupted restart leaves a hold. A pending withdrawal before the last check prevents commitment. Cancellation alone provides no confirmation.

The [14 schedules](drain.json) run with two scope choices and both dummy result bits. In the cooperative model a queued result could still become visible after invalidation, before the owner confirmed drainage. No tracked byte remained available after that confirmation. A receiver that secretly retained a copy defeated the model. **One byte was still visible after a false confirmation.** Constant readiness also reveals that a result is available. It provides no timing protection. No model of these transitions can prove erasure of real buffers.

## Reproduce and decide

From this directory on macOS or Linux with Python 3.10 or newer, run the following commands. The process tests use temporary directories here and remove only their own synthetic reservations. Timeouts limit waits and supply no performance measurements.

```sh
python3 -I -B -S test_owner.py
python3 -I -B -S test_handshake.py
python3 -I -B -S test_evidence.py
```

Reject peer acknowledgment as evidence of drainage. Hold the trusted-observer variant until a deployed boundary can actually account for all copies. For the next comparison keep source, cache and private answer in the same authorized process. Export only preapproved aggregate measures. Require fresh fallback when authority, continuity or isolation is uncertain. Count donor cost, memory reservations, cancellation and background progress separately. No speed, correctness or privacy credit follows from these simulations.
