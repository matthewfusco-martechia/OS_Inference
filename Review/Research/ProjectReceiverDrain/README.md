# Does long-chat workspace survive into B's first private chunk?

One isolated comparison repeats [combined screen 32K, command 24](../../docs/prefill/project-cycle2/evidence/c-screen-32704-01/data/24.json). This diagnostic has no release, answer-quality, capacity or tail-latency authority.

## Evidence and hypothesis

The original estimate peaked at **12,878,957,040 bytes**, only **5,944,848 bytes (5.66945 MiB)** below the strict 12 GiB ceiling, 735 ms before B's first prediction. All 78 polls succeeded with a 794 ms median gap, no reported compression or swap-outs. Only three of 4,540 process samples across the 42 commands exceeded 11,800 MiB. All three came from B's prefill in this command. The lower intervening estimates reflect a drop in the mapped-wired counter. Total resident bytes kept rising.

In the pinned reader at `17f588fd`, ProjectReader.swift lines 59–70, 169–182 and 665 allocate B's private pitch of 2,560 rows × 1,152 bytes/layer = 2.8125 MiB/layer. The final four resident increments before peak were exactly 8, 8, 8 and 7 of those units. Three more layers could exceed the observed margin if the same overlap continued. This numerical match cannot identify the next allocation or establish a continuous peak.

[Command 27](../../docs/prefill/project-cycle2/evidence/c-screen-32704-01/data/27.json) served the same 1,024-token private ticket earlier, at read-1250 instead of decode-8. Both retained 1,642.5 MiB of KV. In command 24, dirty memory exceeded 27 by ~1,240 MiB just before B and ~1,223 MiB at B's peak, then by only ~12 MiB after the first evaluation. The earlier interruption crosses several existing cache clears in A. In command 24 the next normal clear after chat is at B's private chunk boundary (ProjectReader.swift:696). A large **reusable MLX pool** is a possible explanation. Neither counter is a direct measure of that pool. The earlier partial-edit [allocator diagnostic](../ProjectReclaim/README.md) addresses a different request and preserved state.

## Registration

Four fresh processes, one experimental executable and exactly one loaded workload. The registered label selects the treatment. Changing an environment setting cannot reorder the arms.

| Index | Run label | After B admission, before B allocates its tail | Pair |
|---|---|---|---|
| 0 | 32704-drain-000 | Observe only | First, base |
| 1 | 32704-drain-001 | One Memory.clearCache() | First, trial |
| 2 | 32704-drain-002 | One Memory.clearCache() | Second, trial |
| 3 | 32704-drain-003 | Observe only | Second, base |

Both arms retain A's authorized 30,660-row public prefix and independently backed A and chat states. The additional action requires the actual matching project object, A's 2,560-row tail with 2,064 active rows and the private chat's 1,536-row tail with 1,030 active rows. B's ordinary planner still charges 1,530 MiB held, 112.5 MiB new tail and 112.5 MiB future chat reserve under 2,560 MiB. There is no eviction, reserve transfer, extra synchronization, peak reset, precision change or retry.

The app and existing probes are untouched. `stage.py` validates the full combined source inventory and generates only changes to ProjectReader.swift, CombinedContract.swift and an isolated build recipe. The receipt binds the compiled executable and the 20 Release objects measured before and after linking. It cannot reconstruct the historical toolchain, prove the contents of every loaded framework or attest a machine.

`audit.py` authenticates all 42 raw rows, frozen registration, verified results and independent natural and forced controls 00/05 (A), 01/06 (B), 04/09 (chat). It requires the original owner rejection, all 21/28/7 natural IDs through stop, separate final digests, exact sharing decisions, slot histories and private chat served after A's eighth ID and before its ninth. **A still fails all four answer fields.** B and the chat must match their correct results. The test has no repeated standalone controls in its own binary. The controls are the published original ones.

Every event retains the combined clocks, power and ACK protocol. The additional `receiver_drain` object on event zero has integer nanosecond offsets relative to A's `clock_ns`. Add that spawn-relative value before comparing with footprint sample timestamps. The object brackets the optional action and the existing post-evaluation clear with MLX active, cached and cumulative peak counters, then records task lifetime RSS and physical footprint through the final audit, before output and ACK. These are sequential readings. Changes around the ordinary later clear are reported separately because pending allocator releases can shift the counters. No counter is added to the process estimate. A B-window sample is timestamped at poll completion.

### Decision fixed before collection

- Stop on any identity, work, ownership, callback, order, audit, AC, in-process swap-out or sampling failure. Require no compressed/swapped bytes, no misses, no coverage gap over 1.5 s through ACK, at least four samples during B, three between the pre-tail action and B's existing clear, and one from B's first ID to its return. Keep every sampled process peak strictly below 12 GiB. Report system counter changes between launches separately. No pressure history or true continuous peak is inferred.
- For **each** base/clear pair (0,1) and (3,2), require unchanged active bytes across each pre-tail action, identical cached bytes across the no-op, and a drop of at least 512 MiB in the trial's pre-tail cached bytes. Both the whole-process and the B-window sampled maxima must independently drop at least 512 MiB. Any byte of increase in the MLX peak, lifetime RSS or physical footprint fails the pair. Record the private-chunk and post-first-ID windows separately.
- Permit at most 3% increase per pair in B's first-ID and call times from B start, last callback and last return from A start, and full elapsed process time including load, audits, ACK and exit. Record B wait from original arrival and chat wait to first text. Time spent checking, clearing, or waiting stays charged. No timing credit for unsuccessful A.
- Keep a valid comparison miss visible. A complete diagnostic requires all four attempts. No swapping order, cherry picking, continuation past a failed integrity check or rerunning a started index. A high-water safety stop in a base run can preclude testing the trial. Even a positive result needs separate repetition and quality work.

## Reproduce offline

From the research root with Python 3.10+ and the published parent package present:

~~~sh
R=Research/ProjectReceiverDrain
python3 -I -B -S "$R/test_drain.py" -v
# Optional, in memory only, when the original sibling is available
BASE="$PWD/../project-combined"
python3 -I -B -S "$R/test_drain.py" -v --combined "$BASE"
python3 -I -B -S "$R/stage.py" --combined "$BASE"
~~~

The CPU tests inject synthetic telemetry and counter changes into copies of the published shape to exercise rejection and comparison logic. No test result is a physical observation. Expected source inventory for the generated slot is `8bf20b888b0ab81e1b3ddf9044aa9c96ef330d48ab819b506f2ccb301dcdfcfb`. The parent plan is `5e65ecee1d6eefdb3c69107c5f3a86c4cbb1ccb4e86239a812f3fcb45351fcd1`, the parent registry is `5b97f3a4635239c8b9759e40e56f4542dc1e922cb4ea8061762ded50faa22c91`, and the public package index is `a2b954d21de9656d00bcdb38a4b188d308161f3f722478ce4c563706d5cd46d9`.

## Supervised queue owner only

Use the [original combined setup](../ProjectCombinedCheck/README.md) with the same registered model M, tokenizer T, verified fixtures F, Python PY with tokenizers 0.22.2, approved Release dependencies XCODE, exclusive AC launcher LOCK, and the pinned sibling BASE above. Supply new absolute S and D under an existing private `.build` directory, plus a separate new absolute OUT under an existing parent. Keep the source and executable receipts, plan pin and final registry digest outside D and OUT.

~~~sh
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
R="$PWD/Research/ProjectReceiverDrain"
python3 -I -B -S "$R/stage.py" --combined "$BASE" --out "$S"
bash "$LOCK" bash "$S/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --combined "$BASE" --out "$S" --check
job=(--native "$BASE" --tokenizer "$T" --model "$M" --fixtures "$F" --binary "$S/project-probe")
PIN=$(bash "$LOCK" "$PY" -I -B "$R/study.py" init "$D" "${job[@]}")
printf '%s\n' "$PIN" > "$D.pin"
for i in 0 1 2 3; do
    bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" "${job[@]}" --pin "$PIN" --index "$i" || exit 1
done
STAMP=$("$PY" -I -B "$R/study.py" seal "$D" "$OUT" --tokenizer "$T" --pin "$PIN")
printf '%s\n' "$STAMP" > "$D.stamp"
python3 -I -B -S "$R/study.py" replay "$OUT" --pin "$PIN" --stamp "$STAMP"
~~~

Use a Bash shell for the argument array. The registration and supervised steps regenerate inputs, check the original parent using its tokenizer verifier, and check input and binary identities. An incomplete attempt leaves its marker and any partial records in the private directory. Only complete, independently replayable numeric records and their registration enter OUT. The portable API is `replay(Path(OUT), PIN, STAMP)` in `study.py`. It needs the pinned public parent and its offline helpers. It verifies identity against all public IDs and the exact previously scored answers. For a second independent decode and score pass, use the approved Python without `-S` and add `--tokenizer "$T"` to replay.
