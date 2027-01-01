# Bounded forwarding of a synthetic end frame

**Keep the comparison disabled.** This study asks whether a local relay can detect a disconnect between acknowledgement and deliberate closure, while counting time spent collecting the frame before forwarding. The baseline is the fixed [NaturalSource](../NaturalSource/README.md) encoder vector. Its 326 zero words cannot prove EOS or active state.

Run from this directory on Python 3.11 or later with anonymous Unix stream socket pairs.

```sh
python3 -I -B -S test_link.py -v
```

The tests use same-process socket traffic and synthetic clocks. The library takes existing endpoints. Only the test constructs pairs. No process launcher, coordinator, disk journal, credentials or measurement is included. The pressure test requests a small socket send buffer. Platforms that ignore this request might never reach backpressure and should report that limitation.

## What can be replayed

Each endpoint accepts a single ordered sequence. The header contains a four-byte type and unsigned big-endian 32-bit length. MARK transports an opaque marker. PRE1 carries a 40-byte preamble. END1 carries a 1,376-byte frame after upstream EOF. ACK1 carries a 40-byte reply followed by a separate completion byte and write-half EOF. OUT1 carries up to 8 MiB of newline-terminated output and final EOF. The completion byte belongs only to the relay. It must never be forwarded as part of the worker reply.

The tests reject unknown, repeated, premature and sixth messages. A valid acknowledgement followed by disconnect before the completion byte is rejected. Surplus reply bytes, crossed digests, missing EOF, partial records, cancellation, changed observations and expired budgets also fail. A separate 512 KiB transport-only payload exercises backpressure. It deliberately has no valid relationship to the synthetic frame. This layer checks the envelope and the sender’s binding to the preamble. The receiver must still validate the frame, bind stdout to its digest and score the answer.

## Independent review still required

| Question | Evidence the owner must verify before reporting a physical result |
| --- | --- |
| Did forwarding hide a slow start? | Record the first original worker frame byte, exact frame EOF, actual reply closure, first complete stdout and direct exit on a shared monotonic clock. Preserve observations as they occur. Apply the earliest of the request deadline, first byte plus two seconds, and complete output plus 250 ms. Include time spent buffering. Publish only relative offsets, bounds and failure classification. The original worker timer and monitor stay in force. |
| Were there extra commands? | Validate the exact admitted command sequence, executable and argument identities, original child start, independent exit, reap and group clearance. Reconcile all command events with the frozen schedule. Publish only role counts and discrepancy totals. Five messages on one pair cannot establish the number of child processes. |
| Were fixed controls complete? | Independently replay all 21 matching fixed rows and their successful seal under the [original retry gate](../FitTransferRetry/natural.py) before natural assembly. Check the separate assembly, ordered positions and immutable predecessors through [NaturalPackets](../NaturalPackets/seam.py). Report aggregate coverage and first refusal. Keep the unrun suffix distinct. |
| Who owned the evidence? | Verify exclusive peer custody, precommit readback, quiet output before acknowledgement, independent durable storage, raw stdout and stderr, original score, native witness and acknowledged journal tail. Keep sensitive bytes and identity bindings local. |

A synthetic clock checks arithmetic only. Anonymous socket addresses cannot authenticate a peer. A sender can supply misleading observations. The next decision requires independent supervision and retention. This transport study grants no eligibility, quality or timing credit.
