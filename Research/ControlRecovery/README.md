# Automatic prefix comparison at 8K

**Control 06 is usable for offline checks. Live comparison remains on hold.** The historical record for agent B contains 28 predictions through the natural stop. Its answer passed the independent scorer, all 8,192 prompt rows were processed, and the active cache contained 8,219 rows. No automatic cache hit, live inference or new latency observation occurred in this study.

## Historical evidence

We checked the one previously released agent B event in the [8K screen](../../Review/docs/prefill/project-cycle2/evidence/c-screen-8192-02/index.json) against its plan and verified report. An isolated, offline replay verified 37 files, loaded the registered tokenizer and rescored the saved IDs. The independent scorer found no foreign answer fields. The recorded active state matched. This verifies the historical data. It does not reconstruct cache contents or measure how a new model would respond.

The first public replay treated the report’s verified count as a Boolean and stopped. The corrected check requires 42 verified entries, matching both the command count and the run count. Only entry 06 is used here.

The audit checked the 19 files of the tokenizer package against the published wheel. An earlier interpreter framework failed its signature check. A restricted trust-service check also failed. The completed audit used an independently verified Apple-signed Python 3.9.6 framework, the pinned package and isolated imports. No installation was needed. The tokenizer, local interpreter, checkpoint, inputs and process receipts remain outside the repository.

## What the proposed four runs must establish

Use the [existing case order](../PrefixComparison/README.md), one independently verified executable, one donor identity and a protected private chat reservation throughout. Disable lookup for both fresh positions. In the middle two, check what was actually selected. Only authenticated receipts from completed positions may advance to the next one. Preserve interruptions and rejections.

| Position | Lookup | Expected reused rows | Expected processed rows | Planned private capacity | Planned total KV |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Off | 0 | 8,192 | 8,704 rows | 765 MiB |
| 1 | Automatic | 6,144 | 2,048 | 2,560 rows | 495 MiB |
| 2 | Automatic | 6,144 | 2,048 | 2,560 rows | 495 MiB |
| 3 | Off | 0 | 8,192 | 8,704 rows | 765 MiB |

At 46,080 bytes per row each total includes the same 270 MiB donor and 112.5 MiB private chat reservation. The modeled 270 MiB difference is a KV reservation only. Verify actual reserved bytes, process peak, startup coverage, both swap directions, donor preparation, user-visible wait and correct completion separately. Reuse cannot count toward the fresh-read goal.

## Synthetic failure tests

[owner.py](owner.py) tests one fresh position using fixed dummy byte strings. Two child processes race for one claim. Only one can succeed. The test interrupts a process after recording the first read but before acknowledging it. Recovery preserves the attempt as spent. Withdrawal before delivery or close blocks the operation. Successful local close never grants permission or qualifies a run.

[history.py](history.py) checks all four proposed positions. It tests receipt order, common identity, slot costs and prior outcomes. The negative cases change individual fields and recompute local hashes so that a valid checksum alone cannot hide a contradictory result. A consistent invented history can pass this structural check. Independent authentication and durable revocation remain the responsibility of the trusted host. A local journal cannot attest a real identity or defend against modification by someone controlling its directory.

## Reproduce

Run in this directory with Python 3 on a POSIX system.

```sh
python3 -I -B -S -m unittest discover -s .
python3 -I -B -S history.py
```

The public replay checks control 06 against the repository and recomputes reservations. It checks the recorded results of the separate tokenizer audit without importing that environment. Synthetic tests use temporary files and child Python interpreters only. They never launch the reader.

## Next decision

The [earlier link tests](../ReaderLinkReview/README.md) did not qualify startup. Require the existing migration, a protected owner, a common scoring binary, real cancellation handling and a separate post-exit review. Only advance on exact IDs through stop, matching active state, independent correct scoring and private isolation. The other two incorrect 32K controls, the three missing fresh controls and both historical background regressions remain open.
