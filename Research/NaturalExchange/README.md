# Synthetic end-frame acknowledgement

## M5 Pro result

The Swift worker and the independent receiver completed one exchange. The retained 1,376-byte frame and 40-byte acknowledgement matched the fixed reference. The receiver observed exactly three output bytes, a clean EOF on both streams and a successful child exit and reap.

A single M5 Pro on AC compiled and executed this synthetic fixture under one exclusive supervisor. The four admission checks recorded 98–99% CPU idle and 0% maximum GPU activity. The 13 guard records showed no swap change. Compiler, worker, supervisor, wrapper and independent review returned zero. The build used one compiler job and no optimization. Exchange timestamps in the summary are relative to the handoff. They describe transport ordering only.

The [observation](observed.json) contains the reviewed aggregate. The [offline replay](replay.py) checks its integrity, guard thresholds, claims and known answers. It cannot independently authenticate process identity. The original supervisor record, streams, executable and machine paths remain private. There was no Qwen request, real end state or scored answer.

```sh
python3 -I -B -S replay.py
python3 -I -B -S -m unittest discover -s .
```


## Question and baseline

Can a writer make its final output conditional on an acknowledgement of the exact frame? [NaturalSource](../NaturalSource/README.md) established a fixed encoder vector. Its first example supplies the entire frame here. The new boundary is the return message and its EOF before the three stdout bytes. The 326 zero words cannot represent a valid end witness or test byte order.

[Exchange.swift](Exchange.swift) is the exact synthetic worker source. It requires Foundation, CryptoKit and Darwin. It takes no arguments beyond the executable name. A separate supervisor must supply exclusive anonymous pipes and enforce isolation and cleanup. This directory supplies no launcher.

| Channel | Required content |
| --- | --- |
| Frame, FD 3 | ASCII `FITEND01`, 32 bytes of `0x5a`, raw SHA-256 of stdout, then 1,304 zero bytes and EOF |
| Reply, FD 4 | ASCII `FITACK01`, raw SHA-256 of the complete 1,376-byte frame, then EOF |
| Stdout | Exactly `7b 7d 0a` in hex, then EOF |
| Stderr | Empty with EOF |

The worker rejects a pending reply or closed reply channel before sending. It writes and closes the frame channel, handles split reply reads, checks all 40 reply bytes and EOF, closes the reply channel and then writes and closes stdout. Its local two-second deadline covers the exchange.

## Independent check

From this directory with Python 3.11 or later, run

```sh
python3 -I -B -S audit.py
python3 -I -B -S test_exchange.py -v
```

The first command verifies the source digest and prints expected SHA-256 values. The second runs ten offline tests. All passed, including a one-bit mutation at each of 1,416 retained positions and five changes to the frame with recomputed acknowledgements. The synthetic clock examples use invented values. The tests also reject truncated or surplus bytes, a changed newline, diagnostic output, incomplete or reversed event order, expiry, failed exit and ambiguous cleanup. Neither command compiles or runs Swift.

| Expected bytes | SHA-256 |
| --- | --- |
| Frame | `734a7bebf9428cb1c8c5697c1538610d919208b4f75ce28b3e0653bb4e04cd2c` |
| Reply | `9797e696e92dadc92f65b13d1e3479d1c445f375cb82f31021a933801b86f651` |
| Frame followed immediately by reply | `d35fbdc93d6396256025e9fae2d2ee9174948f8822e2982b7d9dd6cd4c811f49` |

## Observation requirements

The receiver must observe exact frame EOF, check the full frame, exclusively retain the frame and proposed reply together, synchronize and independently read back the bytes before replying. It must check for premature stdout through the reply write and then close its reply endpoint. A failure remains a failure even when a complete retained file exists.

For a separate observation, pass independently obtained retained, stdout and stderr bytes to [audit](audit.py) with monotonic nanosecond observations, exit codes and cleanup flags. All clock values may use a common offset with handoff at zero. The exchange order is handoff, frame EOF, readback, observation just before closing the reply, first stdout observation and stdout EOF strictly before the deadline. The deadline must fall within two seconds of handoff. The direct exit observation may precede the read of buffered stdout. Require a successful reap, no surviving group and closed handles after both stdout EOF and group clearance. The five-second bound relative to handoff is necessary but weaker than the separate command-start deadline. The external supervisor must enforce the original command and total limits.

These are observation brackets. The digest can be computed by anyone with the frame. Matching bytes alone cannot establish the writer's identity, delivery, durable storage or the instant when stdout was written. A valid projection still requires authenticated execution and independent review. No inference, quality, timing credit or permission to advance follows. Preserve all prior refusals, the 21 fixed controls and their seal before any natural completion, the original scoring and independent state checks.
