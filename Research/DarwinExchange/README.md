# Darwin file and exit notifications

Can a receiver distinguish a confirmed write from a clean process exit when both notifications arrive together? The synthetic cases accept a file notification followed by exit, or both in one batch. Exit alone fails even when the final output bytes are correct.

## One physical result

**The synthetic worker passed once on an AC-powered M5 Pro.** This was a fresh Swift build on the exclusive queue. Both commands, the supervisor, its wrapper and the separate receipt verifier exited successfully. Thirteen guard checks recorded no change in swap counters. Admission readings showed 94–99% CPU idle and 0–1% GPU use.

| Observation | Time from handoff |
| --- | ---: |
| Registered exit watch | 0.316 ms |
| End of frame | 168.813 ms |
| File write notification | 169.250 ms |
| Three output bytes observed | 169.274 ms |
| Exit notification | 169.792 ms |
| Direct wait returned | 169.816 ms |
| Group confirmed absent | 169.838 ms |
| Retained outputs and closed resources | 170.653 ms |

The [observation](observed.json) records monotonic offsets. These times include process startup. They measure one transport check, with no inference or scoring. The worker posted a file event before the separate exit notification. The simultaneous case below was simulated. No untrusted worker, private question or original model was used.

## Baseline and change

[NaturalExchange](../NaturalExchange/README.md) uses a pipe for standard output. Here the [Swift fixture](Exchange.swift) checks its session and group, a read-only character input, two private unlinked regular files for output and diagnostics, and the directions of pipes 3 and 4. The same 1,376-byte frame and 40-byte acknowledgement bind the synthetic output `7b 7d 0a`. The writer waits for the reply and EOF before writing stdout. A regular file has no pipe EOF to establish finality.

The receiver requires the exact frame and EOF, readback of the frame and proposed reply, an armed file watch before reply release, and unchanged empty output through the reply write. It checks for a write or extension notification, the three expected bytes, a process exit notification, a successful direct wait and reap, no surviving group and unchanged output with empty diagnostics. The deadline is the earliest of two seconds from handoff, 250 ms from observed output, five seconds from command start and 60 seconds from the aggregate start.

## Offline replay

From this directory with Python 3.11 or later and the sibling NaturalExchange study present, run

```sh
python3 -I -B -S -m unittest discover -s . -v
```

The suite has 18 source and simulated tests plus three checks of the public observation. One compares the two pinned Swift sources against their respective digests and checks the shared byte vectors. Two exercise separate and simultaneous notifications. Five reject an extra command argument, altered adoption bytes, exit without a write notification, premature output and a mismatched child session. Ten more change the generation, session, descriptor mapping, direct status type, surviving group, flags, deadline, file notification time, exit notification time or reap status. Each of those ten recomputes the transcript digest before checking rejection.

[simulate.py](simulate.py) injects a split frame, virtual clock, fake files and scripted notifications into the receiver. Its local names `os` and `select` both refer to the in-memory fake. [audit.py](audit.py) checks supplied bytes and event order. The example paths, IDs and command descriptions are invented. No Python code launches a child or compiles Swift.

## Interpretation

Preserve the write-notification requirement even on a clean exit. The offline tests cannot recreate Darwin notifications, file inheritance, durable storage, process ownership or cleanup. The local verifier also checked the binary, adoption record, journal, files and exit receipts. The public files omit the launcher and raw receipts. In particular, the generation digest binds a claimed adoption to one handoff. It cannot prove a kernel process identity. The receiver and event-source digests in the transcript are comparison constants. The live collector still needs independent runtime verification, including the required 550 ms monitoring interval and the original evidence journal. No inference, score, timing credit or permission to advance follows. Preserve all prior refusals and all 21 fixed controls and their successful seal before natural completion work.
