# Read revocation at a pipe boundary

**Reject the claim that a withdrawal request prevents all later byte visibility.** A sender validated the next write, observed a withdrawal request and committed one marker byte before the revoker could acquire the lock. The receiver read that byte after revocation took effect. It rejected the read, but it had already seen the byte.

The [automatic prefix comparison](../PrefixComparison/README.md) must keep project and private data isolated. This rehearsal tests one proposed way to transfer already authorized content. It contains no user data and provides no evidence of exposure in the app.

## Reproduce

From this directory, with Python 3.10 or later on macOS or Linux, run

```sh
python3 -I -B -S rehearsal.py
python3 -I -B -S test_rehearsal.py
```

The harness uses one process, an anonymous pipe, a lock, a thread and fixed synthetic markers. A thread event forces the disputed ordering without sleeps. The two-second waits detect a stalled rehearsal. They provide no service deadline or latency measurement. The [aggregate result](evidence.json) contains event order and counts only.

## What happened

The control completed the agent, donor and private chat reads once each in order. The race followed the same first two reads. The trace starts at the private chat request.

| Order | Observation |
| --- | --- |
| 1 | The requester reserved its one use. The sender validated the next write while holding the issuer lock. |
| 2 | The revoker set the pending flag. The sender observed it through the test barrier after the final policy check. |
| 3 | The in-progress write committed one byte to the pipe. The sender released the lock. |
| 4 | The revoker acquired the same lock and invalidated the trial. This is the **linearization point** for effective revocation in this test. |
| 5 | The receiver inspected the queued byte. The subsequent policy check denied acceptance. A further write was denied. |

The race produced one write after the request, zero writes after effective revocation, one byte visible after effective revocation and zero completed private reads. Six regression tests include ten withdrawal boundaries for each of two scope labels and a forced request inside each of the three chat writes for both labels. Withdrawal between the donor and the first chat validation prevented every chat write. Withdrawal after completed receipt could only refuse the final check.

The sender permits **one outstanding byte** and the test enforces that limit. Larger messages, kernel queues, decoded arrays and copies may retain more data. These schedules cannot determine a bound for another implementation. The scope labels share an address space. These results establish no process isolation, restart protection, erasure, authorization of live inputs or model performance.

## Next decision

Keep private content inside the scope that owns it. In a separate synthetic isolation test, let the requesting process submit an opaque operation and receive only an authorized result. The owner should serialize final result commitment with authority withdrawal. Record withdrawal request, effective invalidation and acknowledgment separately. Track every outstanding buffer, including output queued before invalidation.

Before advancing, verify that a receiver outside the private scope cannot open the source or inspect raw markers, that withdrawal before commitment blocks release, and that a stale or replayed operation fails after restart. Force withdrawal while output is queued and count bytes still observable after acknowledgment. If the contract requires zero visibility from the instant of the request, this pipe design fails. A later acknowledgment cannot retract a byte already delivered.
