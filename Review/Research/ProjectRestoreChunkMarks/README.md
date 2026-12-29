# Which existing B cache evaluation contains the high?

This observation is specific to job 09 of the [capped 32K restore](../ProjectRestoreCapCheck/README.md). The [earlier analysis](../ProjectRestorePeak/README.md) found two equal process maxima before B’s first callback. The original records cannot place either within a particular chunk. The unchanged-job trigger for RestoreOverlap stays closed. This observer adds no attention split, changed cache allocation, extra GPU evaluation or new synchronization.

## Fixed source and control

The generator first renders the verified v9, fit, service and cap sources. It changes only the staged ProjectReader.swift and Probe.swift. The original source directory, linked Release inventory checks, private stage requirements, per-process cache setting, ephemeral storage, controls and failure gates remain intact.

| Item | SHA-256 or revision |
|---|---|
| Parent source | `888664cc3d97e8681d0f29c0c21ce7994b4ffa1b` |
| Cap stage receipt | `2ced01d02605878e36f0fef0b5f0be12411ee856f4b6ed0cb1e21b090b8b67d8` |
| Generator | `6b797ea10738d697cb4166201dcc2e1f981b797b4ba74b9b8e59aa2acca72cbe` |
| Swift observer | `9dcd238d9d0a6931d83659704d0369feb4ce3e8b221c87a866cf1875cc9a4d97` |
| Generated source tree | `f1943ad9b684b5b9fe67ca823867c3921fde354403060e416fe6a5a653b54f47` |
| Stage receipt | `31ebf649be4571cb2f9612ed5d703417427943b94a70d82ccfc46a2f3a1b8c06` |
| Review adapter | `8d89de3d6b74ceb8a4753ebeb87f851da78cd0a62255fe863b8a859c64ce4c1d` |
| Earlier cap 09 record | `c08f8b14cfab899a99d15e84195b73c9c69cd793ffcf727b97f85379c87e86af` |

From the review root, the first command runs only synthetic Python tests. The optional second command adds in-memory rendering and a calibration using the earlier sealed 09 with **invented test marks**. This cannot locate a peak. The third prints the offline source receipt.

~~~sh
D=Research/ProjectRestoreChunkMarks
P=../project-admission
REF=docs/prefill/project-cycle2/evidence/rc-32704-01/data/09.json
python3 -I -B -S "$D/test_marks.py" -v
python3 -I -B -S "$D/test_marks.py" --parent "$P" --reference "$REF" -v
python3 -I -B -S "$D/stage.py" --parent "$P"
~~~

For the coordinator only, under the existing guarded protocol with a new private absolute slot S and the original pinned XCODE Release tree, use the following. No build or launch is performed by this checker.

~~~sh
umask 077
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S"
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check
bash "$S/scripts/project/build.sh" "$XCODE" service serial
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check-build
~~~

The runner should use the same binary for unmarked controls and the marked case. With the switch absent there is no observer or extra field. Only `OS_PROJECT_RESTORE_CHUNK_MARKS=1` on `service 32704-service-09 fit-edited` is accepted. Preserve the original service and fit flags, phase descriptor, key handling, owner checks, exact A, maximum foreground, B, refused replacement and all snapshots. A and B still fail the previously recorded edited answers. Keep those failures. Do not infer ordinary chat quality from the forced ticket.

## Timing and replay

Only B, slot 1 after successful A and ticket publication, can arm this observation. A weak mapping identity and the original authorization bind the 16,352-row prefix, 16,384-row mapping capacity, paused-state geometry and the 2,430 MiB B admission under 2,560 MiB. The observer retains 112 UInt64 cells (896 payload bytes) and no arrays of model values. It records exactly seven 2,044-row chunks followed by 2,043 rows. The singleton that seeds generation is outside the eight windows.

The only extra stdout field is `chunk_marks` with `schema=1`, `slot=1`, `prefix_rows=16352`, `prefix_capacity=16384`, and `marks`. Each of its 16 arrays contains `[lo,hi,edge,elapsed_ns,active,cache,peak]` using the actual half-open input range. Edge 0 reads active, cached and sticky MLX high bytes then records time immediately before the original `eval(tail.layers)`. Edge 1 records time immediately after it, then reads those counters before the existing clear. Both times use the same child-relative origin as B’s callbacks. Turn and process times retain all costs. The narrower interval omits construction of the lazy graph and any work outside the original eval. Counter reads are sequential and can perturb dispatch.

1. Authenticate the full earlier sealed cap study and the new evidence independently. Load [review.py](review.py) via a pinned `runpy.run_path`. Call `strip_marks(rec["row"])` only for the marked command. Substitute the returned copy and omit only the supplemental top-level `sweep_ns` when replaying through the original cap/service guards. Never discard either value from the new archive. Reject any marks on unmarked controls.
2. Call `analyze(rec, reference)` with the complete normalized marked process and the entire original sealed 09 process. The additional check binds the original digest and compares all forced IDs, disk, active state, ledger, boundary and snapshots. It does not validate the surrounding launcher or replace ordinary replay. The private `_analyze` test seam omits the reference pin and must not be used for registration or scoring.
3. Each successful process sample needs one `sweep_ns` pair [start,end] in spawn-relative monotonic nanoseconds. Spans must be distinct, ordered and nonoverlapping. Each rounded original sample timestamp must lie within its corresponding span allowing 1,000 ns of clock rounding. Keep failed terminal polls under the original rules. No sample is synthesized for a missed poll.

The adapter adds `entry_offset_ns` once. Its chunk indices 0–7 report spawn-relative start, end and elapsed ns, pre/post active, cache and peak bytes, number and maximum bytes of strictly contained sweeps, and number of maximum ties contained. `peak_ticks` counts **all** ties at the process maximum. `peak_sweeps` counts ties contained within any evaluation. `peak_chunk` is present as a number only when every maximum sweep lies strictly inside one and the same window. An endpoint touch, split ties or an uncovered maximum yields JSON null. `mlx_first_peak_chunk` requires the reported MLX high to increase to its final value across the same two readings. An earlier or between-window high is unresolved. `same_chunk` requires both indices known and equal.

Agreement would locate two host observations, without proving simultaneous residency of any specific tensor or attributing a cause. Disagreement or insufficient coverage supplies no trigger to change the graph. Preserve complete failures and all earlier results. No timing, memory, release or deployment credit follows.
