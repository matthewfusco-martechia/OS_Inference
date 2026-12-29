# K32/V64 project prefill with fused M5 projections

This source experiment tests whether a full project service can benefit from the 32K projection path. It has **no device results or release authorization**. Use only the single, previously scored 32,704-token fixture set from [SharedReceiver](../ProjectSharedReceiver/README.md). A physical run requires a separately supervised collector and successful independent replays of the exact FastK32 and shared parents. The stopped [fast-k32-01](../../docs/prefill/project-cycle2/evidence/fast-k32-01/summary.json) does not clear that prerequisite.

## Intervention and comparison

The same isolated binary supports both arms. With OS_SHARED_PACKED absent or 0, the original MLX model builds each prompt chunk. Value 1 selects the packed arm. Every other value fails before acquiring a lease. The packed setting appends `-m5-projections-fused-v1` to the execution binding. The authorized account and project scope stay fixed. Each process creates a new lease and an empty reader. No mapping or branch crosses an arm.

* The stager reads seven Swift files bound by the [32K holdout](../../docs/prefill/metal-core/holdout/plan.json). It compiles five unmodified packed and fusion files, extracts only host and profile checks from M5Attention, and adapts the layer graph from M5Unified. No alternate attention source enters the build. The ordinary Qwen3 block owns an immutable MLP. Replacing individual linear modules alone would retain separate gate, up and activation calls.
* Only 2,044-row prompt chunks and the 2,043-row tail enter the alternate graph. Layers 0–38 use naxlocal64 for Q, K, V and down, nax64 for O, and the pinned fused gate/up/SwiGLU product. Layer 39 computes ordinary K and V and calls the original cache update. No later hidden state of this discarded chunk is consumed. Bypassing construction of the unused lazy layer-39 output and logits is part of this graph change. A service comparison cannot isolate fusion alone.
* The existing quantized embedding, norms, YaRN table, causal mask and ProjectLayer attention remain in use. K and V use separate group widths 32 and 64. Each current chunk stays BF16 for attention. The public mapping, append, seal, offsets, private planes, service polls and synchronization, foreground chat, final prompt ID, decoder, grants, cancellation, retry and revocation keep the parent implementations. The shape checks in both arms examine metadata only. There are no extra eval or stream barriers. The packed arm requires the pinned 48 GiB M5 Pro profile. A guard or count failure aborts the process. There is no partial success, or retry on a cache touched by the failed graph.
* [Control8K](../ProjectControl8K/README.md) and the [paired G64 project path](../ProjectPackedDecision/README.md) used seven separate projection calls. The latter's 8K observation saved 2.54% with four wins and missed its screen. [FastK32](../ProjectFastK32/README.md) also changed history conversion in a single fresh reader. This transfer keeps project history and the scheduler fixed. Neither prior percentage nor a kernel rate predicts service time here.

## Offline checks and private staging

From the research root, PBENCH must be the existing private source root containing sourcem5attnl. No model files or developer tools are needed for source checks. The portable tests use the original sibling study scripts and pinned plan in the review tree. Supply both private source roots to exercise the in-memory composition as well.

~~~bash
R=Research/ProjectSharedPacked
PIN=37f99c52db96135a7353cda40f32580c401c0170d10b8ad2e7ef73d9ba53474b
python3 -I -B -S "$R/test_stage.py"
inputs=(--combined ../project-combined --pbench "$PBENCH")
python3 -I -B -S "$R/test_stage.py" "${inputs[@]}"
test "$(python3 -I -B -S "$R/stage.py" "${inputs[@]}" --dry-run)" = "$PIN"
~~~

SharedReceiver stage 01db7d9cdaa3f29243a66cac0973d48a26e60f163683504e58665ab27892bc38 pins the combined inventory at 17f588fd5390862e688b91859d83eeaf2ef7096e. The holdout plan pin is 0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82. Stage SHA-256 covers the parent, full generated file inventory, templates and private input digests. Keep generated files private. The coordinator alone may write a new SLOT under .build and build under the exclusive lock with the parent's pinned Release objects.

~~~bash
test "$(python3 -I -B -S "$R/stage.py" "${inputs[@]}" --out "$SLOT")" = "$PIN"
bash "$LOCK" /bin/bash "$SLOT/build.sh" "$XCODE"
test "$(python3 -I -B -S "$R/stage.py" "${inputs[@]}" --out "$SLOT" --check)" = "$PIN"
~~~

The source check cannot attest the compiler, Release object contents, binary or device. The supervisor must verify those separately, with the original power, lock, footprint, sample-gap and swap safeguards. Use the same five suffixes from the parent stage in both arms, unchanged after project-probe FIXTURES 32704. Keep their exact run names. Key new evidence by both arm and index under a separate registration. Set OS_SHARED_PACKED explicitly to 0 or 1. The original acknowledgement protocol still applies.

## Receipt and pressure

One sorted JSON line with prefix "M5_SHARED_PACKED " and a final LF goes to stderr after normal reports and before ready. It carries schema, run, arm, execution and attempts. Each attempt reports slot, matched public rows, creating, chunks, stock MLX chunk calls, packed products and fused calls in invocation order. Commands 000–002 exercise fresh A, fresh B and private chat. Loaded 003/004 reverse producer and receiver, preserving slots A=0, B=1, chat=2.

| Invocation | Chunks | Packed products / fused calls when enabled | Required MiB | Retained MiB after commit |
|---|---:|---:|---:|---:|
| A or B alone | 16 | 3,120 / 624 | 1,638.75 | 1,520 |
| Chat alone | 0 | 0 / 0 | 23.75 | 23.75 |
| Producer including private tail | 16 | 3,120 / 624 | 1,662.5 | 1,567.5 |
| Nested chat, producer paused | 0 | 0 / 0 | 1,567.5 | 23.75 |
| Receiver cancelled after four IDs | 1 | 195 / 39 | 1,805 | No commit |
| Receiver retry | 1 | 195 / 39 | 1,805 | 1,686.25 |

The two receiver attempts each read only the 2,043-row remainder before the final one-row call. The 30,660 authenticated public rows use 30,720 mapped rows. Direct, creation, private-agent and ticket pitches are 32,768, 2,048, 2,560 and 512 rows. One row costs 48,640 bytes. Agent admissions include a further 2,560-row foreground reserve against the 2,560 MiB ceiling. Chat can spend it while the producer is paused. Retention during the pause excludes that in-flight allocation. This ledger excludes scratch, weights and allocator overhead. Count graph construction separately from actual GPU issue and sampled peaks.

~~~python
import runpy
v = runpy.run_path("Research/ProjectSharedPacked/verify.py")
receipt = v["check_marker"](raw_stderr_bytes, index, arm)
detail = v["check_route"](raw_stderr_bytes, index, arm, decoded_event_rows)
~~~

Arm is stock or packed. Index is 0 through 4. For saved records use the command below with the exact stderr bytes and a JSON array of event rows, omitting the ready line.

~~~bash
python3 -I -B -S "$R/verify.py" --index 3 --arm packed --stderr "$ERR" --events "$EVENTS"
~~~

This supplementary check rejects extra stderr, missing calls, incorrect role order, mismatched reserve/admission records and inconsistent audits. **Retain [SharedReceiverCheck](../ProjectSharedReceiverCheck/README.md) independently** for authenticated parent and fresh replies, exact stopped IDs, visible text and scores, cache digests, clock order, first eligible poll, resources and custody. Successful rows must match the parent's active state and each arm's own fresh control. The two agents share their first four IDs, so the cancellation requires the before/after branch audits and distinct successful retries. These checks cannot establish physical erasure.

Include setup and first-use effects in process comparisons. Preserve the full service clock through both agents, chat and cancellation/retry, including the unchanged private ticket's intended arrival-to-visible wait. Inspect first-ID and completion separately. This small seen workload cannot establish tail performance or unseen quality. A changed reply, cache state, grant, count, schedule, resource guard or chat deadline stops the comparison.
