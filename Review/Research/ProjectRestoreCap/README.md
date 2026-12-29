# RestoreService with a bounded MLX cache

This isolated host tests whether lowering MLX's reusable buffer limit during loaded
service avoids a repeat of the 32K stock process's sampled resident overshoot.
The earlier 12,942,002,624-byte sample remains a failure. A reduction in MLX cache
bytes alone does not establish a lower process peak. There is no change to KV capacity,
precision, grant handling, prompts, responses, snapshot checks or the service ledger.

## Parent and build

Run from the research root. The four portable tests use the public stagers. The
three additional tests with the exact sibling check generated source and disposable
synthetic build receipts. They invoke no compiler or probe.

~~~sh
D=Research/ProjectRestoreCap
python3 -I -B -S "$D/test_stage.py"
P=../project-admission
python3 -I -B -S "$D/test_stage.py" --parent "$P"
~~~

For the supervising operator only, with a new private absolute slot S and the
already pinned Release tree XCODE, the isolated build procedure is

~~~sh
umask 077
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S"
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check
bash "$S/scripts/project/build.sh" "$XCODE" service serial
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check-build
~~~

The root contains one experimental host and an unchanged, source-only
`parent-service` subtree. Validation calls the original serial service's
`check(parent, prior)` before checking the rendered tree. Only the outer
`Research/ProjectSession/Probe.swift` differs. Do not build the nested copy.
The original before/after object proof binds the new stage and all 20 Release
objects. The supervisor must also compare the Release dictionary with verified
fit evidence, use the outer binary SHA, and enforce queue and resource controls.
This directory supplies no launch or qualification mechanism.

| Identity | Pin |
|---|---|
| v9 | 888664cc3d97e8681d0f29c0c21ce7994b4ffa1b |
| RestoreService generator | 2de4f64b10a11859dcae5e9bbbdbae0f9d175e832e394be1ecd35552eaf607d0 |
| RestoreService stage.json | d6b9a12e56d25ca5e4dbaa1b8e3ccdda9bafb7125a43db7d86c28b76ba33d4c1 |
| RestoreCap generator | d03fa1390829bd87c9656d8845c54a41f07b864aca4a2c3420de61d301468b5e |
| Phases.swift.in | 6101c3ac3aa91a86a8a2934f7834e68cbe2cd36e473c2b54081040cb367022ac |
| Rendered source inventory | 5ef151889194d43ed328a1002b77c819ea3dd5ddb5027b8066ff25bf281e8d8a |
| RestoreCap stage.json | 2ced01d02605878e36f0fef0b5f0be12411ee856f4b6ed0cb1e21b090b8b67d8 |

## Receipt protocol

The single loaded reader uses the original service CLI and original stdout object.
The ten jobs and admission/refusal expectations are unchanged. The supervisor
must provide `OS_RESTORE_PHASE_FD` in **every** child. Use an empty, immediately
unlinked regular tempfile owned by this user, mode 0600, opened O_RDWR with
O_APPEND set before passing its descriptor via pass_fds. Require canonical decimal
FD >= 3, distinct from stdin, stdout and stderr. The child checks those bindings,
size and inode at each append. The parent must not write this file and reads
it only after the child exits. There is no key or prompt traffic on the phase FD.

Each record is one LF-terminated line of seven unsigned decimal fields separated by
single spaces, in this order.

~~~text
phase uptime_ns active_bytes cache_bytes peak_bytes limit_bytes rss_high_bytes
~~~

Uptime is absolute DispatchTime, sampled immediately before sequentially reading
the four MLX counters and Darwin getrusage(RUSAGE_SELF) ru_maxrss, in bytes.
Use the same parent clock offset conversion as for the original absolute entry_ns.
The observer does not resynchronize the device. RSS high water is cumulative.
Snapshots do not partition total process memory and must never be added to RSS.

| Code | Observation |
|---|---|
| 0 | Reader initialized, initial limit |
| 1 | Selected limit, before checkpoint identity work |
| 2, 3 | Before opening the restore archive and after verified restore |
| 4, 7 | Immediately outside A or seed generation |
| 5, 6 | Immediately outside direct chat or offer and synchronous private completion |
| 8, 9 | Immediately outside B, including a required refusal |
| 10, 11 | Immediately outside attempted A replacement and required refusal |
| 12 | After service body, including final audits and receipt construction, selected limit |
| 13 | Initial limit restored and checked before stdout |

Codes 12 and 13 follow done_ns. The original service clock ends before those
final checks. Parent process sampling and elapsed cost must include them.
Leaving the launch scope does not prove every GPU resource has been released.

| Jobs | Complete order |
|---|---|
| 00, 02, 05 | 0 1 4 7 12 13 |
| 01, 03 | 0 1 8 9 12 13 |
| 04 | 0 1 5 6 12 13 |
| 06–09 except 32K 09 | 0 1 2 3 4 5 6 7 8 9 12 13 |
| 32K 09 | 0 through 13 inclusive |

On 00–05, the reported limit must never change. During 06–09, phases 1–12 use
min(initial, 201326592). Phase 13 must return to the original value.
The first MLX Swift getter obtains the previous limit by swapping twice under
its serial queue. The corresponding Metal allocator swaps its configured
maximum under a mutex. This host assumes one fresh process, one reader and no
concurrent setter. Later Swift reads use the wrapper's cached value. No independent
hardware acknowledgement of the limit is implied. Recycling a large buffer can
temporarily raise cached bytes above the configured threshold before a subsequent
allocation trims the cache. No forced cache clear or synchronization has been added.

A partial append, invalid descriptor or telemetry failure rejects the process.
Failure inside a nonthrowing chat hook latches cancellation for the next A checkpoint.
The deferred cleanup restores the original limit on ordinary errors. A killed child
can leave a partial prefix. Preserve it as failure evidence without retry or credit.
Only complete telemetry plus the full original checks can support a comparison.
If the initial limit is already at or below 192 MiB the cap did not change.
The existing stopped run supplies no matched counterfactual or quality qualification.
