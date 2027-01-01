# Can Swift send a complete prefix result to an independent scorer?

**The revised interface passed C syntax checking and Swift type checking on an M5 Pro. Runtime behavior remains unverified.** A live prefix comparison needs an independent record of the complete answer and cache state before the host accepts a score. This study asks whether the single-use scoring interface and its cancellation checks compile with the existing owner.

| Attempt | C and Swift exits | Supervisor and wrapper exits | Guard samples | Decision |
| --- | --- | --- | ---: | --- |
| 278 | 0, 0 | 1, 1 | 13 | Hold. The scratch rule required a Swift marker that was absent. |
| 282 | 0, 0 | 0, 0 | 15 | Pass syntax only. Both temporary directories were empty. |

Each run used the exclusive queue on AC power and its own stable swap interval. Both produced empty compiler diagnostics. The first verifier correctly confirmed a rejection. Its zero exit code leaves that rejection intact. The revised scratch rule accepts an empty private directory or the one known owned, empty marker for Swift. Unexpected entries and links fail the check. The second run also changed the C source, header and Swift owner to implement cancellation and retirement. No speed comparison follows from these different inputs.

See [the recorded outcomes](observed.json) for source and journal digests. A successful check requires both compiler exits, the final inventory, a closed journal, successful supervisor and wrapper exits, and independent replay. No worker ran.

## What crosses the boundary

[Control 06](../ControlRecovery/README.md) describes the one recorded 8K answer. The proposed comparison holds the donor, private chat reservation and scorer fixed across four positions. Its total planned KV reservation is 765 MiB for each fresh read and 495 MiB for each automatic hit. These are allocation plans. We have no live hit latency or process memory result.

[Swift](Bridge.swift.in) borrows three buffers synchronously. The [C interface](Bridge.h) exposes no Python types. [The implementation](Bridge.c) constructs owned Python objects before returning. The static checks compare all 24 fields, inspect the isolated interpreter configuration, and reject an exchange of the reused and prefix counts.

| Data | Validation |
| --- | --- |
| 16 integers | Include slot, lookup request, processed and cached rows, active state and allocation sizes. Reject negative counts. |
| Four digests | Each has 64 lowercase hexadecimal characters. Swift also rejects an all-zero string. |
| 28 IDs | Include the stop. The synthetic fixture uses dummy IDs and returns a different status from a score. |
| Three identity fields | Match the fixed project, session and role of this comparison. |

The fixture contains **no model, private text or real answer**. The executable approval stub always refuses, and no installer supplies a candidate type or scorer. Successful compilation cannot enable scoring.

## Cancellation remains an independent decision

The [cancellation handler](cancel.swift.in) requests a veto immediately. It leaves cleanup until the synchronous call has returned and the borrowed Swift buffers have expired. The C code acquires the Python interpreter lock before clearing owned references. A second retirement cannot issue another pending score.

The [final check](close.swift.in) requires one call inside the owner's serialized close. Skipping that call vetoes the pending result. The simulated tests place cancellation during scoring, after return, during cleanup and while the result is pending. They also cover a busy lane, cleanup error, missing or repeated commit and simulated fixture success. These schedules do not execute Swift tasks or CPython.

The next test must cancel a running dummy scorer and verify that the late return is discarded and resources drain once. Actual scoring still requires authenticated startup, a protected installer and a host that checks the permission epoch and withdrawal inside the commit. Verify cancellation, process exit, private isolation and the independent complete answer before counting any latency result.

## Reproduce the source checks

Run `python3 -I -B -S -m unittest discover -s . -v` in this directory. [Interface.swift.in](Interface.swift.in) contains the original input declaration and digest helper with a small local error declaration. The public checks cover the field mapping, fixture and denial paths. The full 16-file syntax check also uses the approved project reader, private build inputs and the pinned Apple Python 3.9.6 headers. Those local dependencies, compiler caches, control data and raw logs stay outside this study.
