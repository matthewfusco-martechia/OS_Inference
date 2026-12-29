# One prefix from registration through finalization

This experiment is conditional on a complete [PrefixDevice](../ProjectPrefixDevice/README.md) pair. Both the original registration pin and the separate evidence digest must come from the coordinator. The four child processes are sequential. Each has one synthetic owner, one unpublished candidate, one cancellation and no second request.

## What changes

The source renderer uses the exact small probe's metadata-only native prefix, observer, Swift no-copy view code and Metal no-copy constructor. The reader and the bridge inventories are pinned to their earlier compiler checks. The fixture links the real [PrefixBridge](../ProjectPrefixBridge/README.md), registry, live gate and both checked byte planners. It passes only numeric test metadata and synthetic IDs. The decode stub aborts.

Only the bridge translation unit redirects its constructor call to a forwarding function. This borrows the original observer until host teardown. It cannot collect or unmap anything. The registry owns the witness and still has the sole take operation. The original no-copy deallocators and native unmap execute unchanged.

1. Charge a 32,704-row CREATE with an authorized 30,660-row prefix. Import 15 × 2,044 rows in 40 layer records per chunk. Seal the mapping. Each active word encodes its plane, head, token index and word number. All 60 spare rows must be zero.
2. Hold 240 MLX views and 240 Metal buffers. Check addresses, sizes and every byte through MLX. Abort before publication and release the direct reference. Reject repeated abort and a wrong-generation cursor. The bridge must still report the entire pending charge.
3. With MLX released first, wait for its callbacks and Swift detach. Verify the GPU can still read the whole mapping. In the reverse order complete the GPU copy and release Metal while retaining all MLX views. Each GPU read checks a completed Metal blit into one reusable 15 MiB buffer using a CPU comparison on the independent output. The longest import buffer is 2,485,504 bytes. Both families must independently block collection.
4. Require 240 callbacks per family, one successful native unmap, and the mapped bytes still charged on a status-only query. The first valid poll must collect exactly that mapping once. Reject replay of the old cursor. Withhold the host acknowledgment once and verify the gate still holds the original total. A separate synthetic acknowledgment clears the transition. Permanently revoke the bridge and require zero lost witnesses.

| Layout | Backing MiB | Gate pending MiB | Remainder MiB | Private fallback before / after take, MiB |
| --- | ---: | ---: | ---: | ---: |
| G64 | 1,350 | 1,462.5 | 112.5 | 3,015 / 1,665 |
| K32/V64 | 1,425 | 1,543.75 | 118.75 | 3,182.5 / 1,757.5 |

One MiB is 1,048,576 bytes. The remaining 2,560-row private tail is an unspent reservation. The fixture never allocates it. A hypothetical new private request includes another separate 2,560-row foreground reserve. Its KV verdict moves from insufficient to unknown after the take. This grants zero bytes and never authorizes work.

## Offline review

From the review root with Python 3.10 or later, run the portable tests. They exercise synthetic, miniature three-file receipts, including the prerequisite replay. No native checkout, compiler, model or device is needed.

~~~sh
python3 -I -B -S Research/ProjectPrefixJoint/test_joint.py
~~~

The separate source inventory check needs the pinned combined checkout. The optional compiler check needs the existing pinned Release objects and the coordinator's build environment. Neither command links or launches a child fixture.

~~~sh
J=Research/ProjectPrefixJoint
python3 -I -B -S "$J/stage.py" --sources ../project-combined
python3 -I -B -S "$J/stage.py"
~~~

## Coordinator only

Use the same registered M5 Pro, original exclusive wrapper and power guards as PrefixDevice. Run these commands only after independently reviewing that sealed result. Use a new slot and record the joint plan pin externally before measurement. The supervisor checks the parent and Release inventory again before each child. It passes a limited environment, with no model path. There is no automatic retry.

~~~sh
R=Research/ProjectPrefixJoint/probe.py
prior=(--parent "$DEVICE_DATA" --parent-pin "$DEVICE_PIN" --parent-evidence "$DEVICE_EVIDENCE")
bash "$LOCK" "$PYTHON" -I -B -S "$R" build prefix-joint-01 "${prior[@]}"
bash "$LOCK" "$PYTHON" -I -B -S "$R" measure prefix-joint-01 --pin "$JOINT_PIN" "${prior[@]}"
~~~

The schedule is G64 MLX first, G64 Metal first, K32/V64 MLX first and K32/V64 Metal first. Any missed acknowledgment, callback failure, extra output, nonzero exit, timeout over 60 seconds per child, observed loss of external power, swap-out change or failed memory guard holds the whole result. Keep private failed attempts in place. Only the complete slot's data directory is for transfer. It contains plan.json, steps.json and seal.sha256. Preserve the evidence digest independently.

Replay with the two published three-file directories and four externally supplied digests. The function signature is replay(folder, pin, evidence, parent, parent_pin, parent_evidence) with canonical absolute Path objects for both directories. It uses the public research scripts and archived host anchors, and never opens the combined checkout or compiler products.

~~~sh
python3 -I -B -S Research/ProjectPrefixJoint/probe.py replay "$JOINT_DATA" \
  --pin "$JOINT_PIN" --evidence "$JOINT_EVIDENCE" \
  --parent "$DEVICE_DATA" --parent-pin "$DEVICE_PIN" --parent-evidence "$DEVICE_EVIDENCE"
~~~

## Scope

Every task resident and footprint high water, Darwin wait4 peak RSS, and maximum observed Metal allocated size must independently be below 4 GiB. Each has a different accounting basis. The Metal samples occur before each of 240 submissions. The metrics overlap and must never be summed. This screens observations and bounds the known buffers. It does not enforce an OS-wide peak limit, prove absence of an unobserved spike or qualify actual scratch, model or private state.

The only cancellation here happens after sealing, with live wrappers on an unpublished mapping. There is no concurrent reader, user credential, published history, inference, timing result or persistent memory credit. A successful transition would establish one specific rollback path on the tested host. It cannot qualify a production reader or authorize fallback.
