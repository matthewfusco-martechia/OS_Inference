# End a 16K reader after the final observation

**Disabled.** This protocol is a proposal for a new collector. The existing 16K comparison requires a complete trace with no missed samples. Its [first attempt](../../Review/docs/prefill/project-cycle2/evidence/turn-window-01/verified.json) stopped during sampling on process 13. An exit during a memory query is one plausible cause. The receipt alone does not establish the cause.

The original reader may finish immediately after the parent's last nonblocking wait and before the system observes that process. This prototype gives a single owner control of normal teardown. It preserves the entire rendering path through the final newline. It adds a single blocking read of one byte to the prepared diagnostic executable. The parent releases it only when the current sample has succeeded, two or more samples exist and a complete frame has appeared. Acknowledging the frame permits exit. It does not approve the answer.

## Reproduce the CPU checks

```sh
cd Research/TurnFence
python3 -I -B -S test_fence.py
```

The tests use private temporary files, anonymous pipes and a second thread to force the overlap. They cover changed output, premature frames, a missing process, duplicate release, nonzero exit and failed sampling. The prepared reader input digest is `0df3ff7be52f27dc1156997d0c10c948b41cd4b014f1ce777ceb52a0079c4d48`. The 8,211-byte result has digest `9be163cd2b233b2ff30a81168c7aefa28e0ecf0ac6c17af64fed5e5a567d7d68`. Reversing the insertion restores the original bytes. Swift syntax parsing passed. No reader or model ran.

## Requirements for a later registration

1. Use a new executable for **both** arms. Restrict this change to the prepared two-turn diagnostic invocation. The original reader, [review](../../Review/Research/ProjectTurnCommitTrial/review.py) and sealed evidence stay unchanged.
2. Set up one empty private regular file for stdout and a new anonymous pipe for stdin. Only the owner may write the pipe. Close duplicate descriptors. Keep the existing process group isolation, timeout, thermal, power, occupancy, swap and cleanup guards. Fail if the child exits before acknowledgment.
3. A single parent runs each due observation synchronously through `advance`. Between polls it calls `advance()` to check for the final LF. Any incomplete or invalid observation must raise. A failed sample, missing exit, broken pipe or failed deadline terminates the series. Never retry a started slot.
4. After the single release, require external wait4 success and unchanged output at `confirm`. Apply all original memory, elapsed-time, independent clock, state and full answer checks. Count time through the actual reap. Preserve the 750 ms poll cadence, zero misses and 1.5 s maximum gap including the tail. Charge any wait for release to the whole process. Report the added wait separately where measurable.
5. Run three audits then six pairs only if every prerequisite passes under the single shared device lock. Earlier attempts cannot supply missing rows. Do not compare total times with prior binaries without identifying the new teardown cost.

No device owner, scheduler, benchmark registration or runtime switch is included. The protocol covers cooperating normal completion only. A crash during a sample still invalidates the trial.
