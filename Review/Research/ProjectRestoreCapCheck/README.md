# A second measurement of the restore memory limit

The [earlier 32K run](../../docs/prefill/project-cycle2/evidence/rs-32704-01/verified.json) stopped on the first loaded process at 12,942,002,624 bytes, 54.46 MiB above the independent process ceiling. Only the controls and save step completed. That result had no phase markers and provides no explanation for the peak.

This follow-up repeats the [full serial schedule](../ProjectRestoreService/README.md) with a new [source stage](../ProjectRestoreCap/README.md). It requests at most 192 MiB of reusable MLX cache on loaded jobs only, restoring the original setting before exit. Released buffers may temporarily exceed the configured value. Live allocations, physical memory, MLX cache, the 2,560 MiB KV ledger and the private reserve are separate. Keep every decision gate unchanged. A completed follow-up cannot retroactively pass the earlier stop or establish causation.

## What a pass means

Start at 8,192. Only a complete, independently replayed run opens the 32,704 check with the same executable. Validate both original fit panels and both service panels including the stock stop. For each of ten prior short jobs and six prior long jobs check every emitted ID, usage record, active digest, boundary, snapshot, admission call and disk byte count. The remaining loaded jobs compare against that binary's fresh controls. Three of the earlier long controls gave wrong answers. Retain those scores. The private 2,048-token fragment tests allocation and cancellation boundaries only. It has no quality score.

Observe the fixed phases on a separate anonymous descriptor with no prompt, output, state, archive key or absolute clock retained. Only relative times and integer counters are allowed. Validate both sides of each turn and the original limit after cleanup. Preserve a prefix on failure. A bracket describes the sampling timestamp. It cannot attribute an allocation or exclude a shorter transient. All registered process samples, observed MLX peaks and sampled lifetime RSS high-water values must remain below 12 GiB. Reject swapped, interrupted, malformed or unlinked evidence. Even a successful run gives no authorization for adaptive routing, unseen tasks or deployment.

## Offline checks

Run these commands from the research root. The first uses unlinked test descriptors and synthetic receipts. The second adds optional source checks against the pinned sibling.

~~~sh
python3 -I -B -S Research/ProjectRestoreCapCheck/test_study.py
python3 -I -B -S Research/ProjectRestoreCap/test_stage.py --parent ../project-admission
~~~

The collector inherits the exact [service CLI](../ProjectRestoreService/README.md). Use the commands there with the new stage and supervisor, a fresh private slot and fresh sealed destinations. Supply `--fit8` and `--fit32` triples to every action. At 32K supply the new capped 8K data, plan pin and evidence receipt as `--short`. Only the coordinator runs the supervised process on the exclusive queue. Keep the original guard, ephemeral synthetic storage and single-use markers. An interrupted registration cannot be resumed.

The catalog accepts a stopped run with its original evidence and exposes the failure separately from later unattempted branches. The derived report distinguishes a changed cache setting from a completed protocol. It does not treat a requested limit as a measured saving.
