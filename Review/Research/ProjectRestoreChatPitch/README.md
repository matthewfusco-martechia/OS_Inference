# Private K32/V64 ticket at 2,304 rows

**Source review only.** The edited shape can fit its KV ceiling under explicit conditions. It cannot be admitted unconditionally. No launch, archive access, new answer result, or release credit is provided. The [RK controls](../ProjectRestoreKeys/README.md) and [capped parent](../ProjectRestoreCapCheck/README.md) stay unchanged.

## Reproduce

From the review root with Python 3.10+ and the standard library, the first two commands use published source and pinned plan metadata. The optional last two compare the original v9 sources and the exact allocator source, in memory only.

~~~sh
D=Research/ProjectRestoreChatPitch
python3 -I -B -S "$D/ledger.py"
python3 -I -B -S "$D/test_pitch.py" -v
python3 -I -B -S "$D/test_pitch.py" --parent ../project-admission -v
python3 -I -B -S "$D/stage.py" --parent ../project-admission --cmlx ../qwen-prefill/Apps/BaselineBench/.build/xcode/SourcePackages/checkouts/mlx-swift/Source/Cmlx
~~~

The [source transform](stage.py) accepts v9 `888664cc3d97e8681d0f29c0c21ce7994b4ffa1b` through the pinned RK generator, receipt `c1420dd74bf8052e8847af1667aa04bd3a6ff8ac7a5cf4fe848f24af2d9ff1c3`. The dry result is `8c9a5c16fe439a237954ecdce5ff05f82e72815954549df22ba5240c905afc08`. It intentionally exposes no materialization, registration, build or launch command. This separate module has a private ABI. Mixing objects from the normal reader would be invalid.

## One stride, two lengths

The sole proposed command is RK fresh-chat 04, with no prefix, reuse, archive or alternate prompt. Both arms have a 2,048-ID private prompt, 256 forced outputs and 2,303 active rows. A future isolated comparison would require `OS_PROJECT_RESTORE_CHAT_PITCH=stock` or `tight` plus the original RK preconditions. Stock retains 2,560 rows. Tight sets the capacity to 2,304 before the first MLX allocation. The same capacity reaches MLX writes, native append, attention and active digest. The original generation loop and both shader files remain byte identical. The aligned page span applies only to the wrapper around the entire eight-head plane.

| Tight plane | Planes | Head stride in bytes | Logical bytes per plane | Minimum whole pages |
|---|---:|---:|---:|---:|
| K and V codes | 80 | 147,456 | 1,179,648 | 72 |
| K scales and offsets | 80 | 18,432 | 147,456 | 9 |
| V scales and offsets | 80 | 9,216 | 73,728 | 5 |

The final half page of each V metadata plane lies after head 7. Treating it as eight padded heads would give a stride of 10,240 and corrupt later heads. The CPU canaries exercise every plane, head, appended row, final unwritten row and outer allocation guard. They reject that incorrect stride.

[Owners.cpp.in](Owners.cpp.in) holds each private MLX descriptor and its Data owner. It derives the logical pointer directly from the live owner. Before first use it checks dimensions, contiguity, type, exact offset, owner, aligned address, disjoint full ranges, Metal shared storage, absent heap, buffer length and allocated size. Only verified V metadata gets an 81,920-byte wrapper for the 73,728-byte logical span. A verified extra cache page is billed but never exposed. All other wrappers remain logical size. The parent tracked Metal no-copy binding is preserved because the original MLX allocator uses untracked hazards. There is no new data buffer and no padding write. Both wrappers refer to the same charged owner.

The [Swift holder](Owners.swift.in) pins the bindings across synchronous generation, native drain, publication and final branch audit. It rejects changed descriptor, owner, pointer or size. The root is bound to one reader and scope and consumed once. Original authorization, cancellation checkpoints and drain remain mandatory. After a failed call, retain the failed attempt and stop. A native failure after the original first-ID callback can have emitted that ID. Do not retry, publish, count a successful answer or infer that the old allocation was returned. Ordinary RK remains a separate comparison requiring a new admission.

## Why the five MiB difference is conditional

The pinned Metal allocator rounds requests above a page to 16 KiB. Its ordinary cache lookup rejects sizes at least two pages larger, so a fresh request or compatible cache hit may cost one extra page on each of 240 planes, up to 3.75 MiB per bank. This is an explicit model of that allocator path. Graph temporaries, arbitrary donation, larger backings, unknown owners, aliases outside the trusted process and system overhead lie beyond it. The candidate rejects missing or larger owners after evaluation. Detecting an invalid owner then cannot protect a past peak. A separate allocation bound is required for live use.

The edited case has 30,660 authorized public IDs and 16,352 matching IDs. A single 16,384-row map costs 760 MiB. A and B each need 16,896 private rows at 783.75 MiB minimum. Count A once while paused. Keep an existing chat charged concurrently with B **and** the new 118.75 MiB future reserve. The [ledger](ledger.py) counts the shared map once and never grants credit for an unobserved retirement.

| Held ticket strategy | Lowest B total | Exact A and chat, B with cache slack | All three with slack | All three plus stock future with slack |
|---|---:|---:|---:|---:|
| Stock | 2,565 | 2,568.75 | 2,576.25 | 2,580 |
| Tight plus 80 separate padded V copies | 2,560 | 2,563.75 | 2,571.25 | 2,575 |
| Tight, verified single backing | 2,553.75 | 2,557.5 | 2,565 | 2,568.75 |

All values are MiB. The first three columns preserve exactly the 2,560-row nominal future reserve. The copy comparison charges another 6.25 MiB for 80 independently sized exact staging buffers. The final column also protects one extra page per future stock plane, bringing its reserve to 122.5 MiB. The source transform uses only verified single backing and stock.

A new B would have 160 pages of remaining allowance for A and the held tight chat combined at the nominal reserve. With exactly 160 extra pages the KV bill reaches 2,684,354,560 bytes. One extra byte defers. A future stock bank with worst-case slack already makes the best pre-B bill **2,561.25 MiB**. Guaranteeing a future maximum request in 118.75 MiB requires an enforced tight or otherwise bounded allocation route. The isolated 04 proposal provides no such production guarantee. The real 12 GiB process, timing, memory pressure and isolation gates remain independent.

## Conditions before a separate experiment

1. Require the independently replayed full RK panel from [KeyCheck](../ProjectRestoreKeyCheck/study.py), external plan and evidence pins, all 512 forced outputs, both original K32 anchors and strict agent quality including both edited cases. The chat is unscored. Keep every previous failure. Require a new authenticated K32/V64 archive identity and record layout before proceeding. Neither the G64 archive nor the new fresh-only execution name grants restoration.
2. Independently attest the Cmlx ABI, exact allocator and shader dependencies, generated inventory, Release products and both host guards. Native compilation, allocator behavior, tracked alias acceptance and real parity remain untested. The private constructor and accessors accept only live trusted MLX handles, never addresses reconstructed from a receipt.
3. Use matched fresh 04 controls under identical supervision and original clocks. In each arm, the charge before allocation includes the 240 extra pages. The extra receipt fields are `chat_pitch` and `owner_bytes`, the latter in native plane order. Usage reports actual retained bytes. No identifiers, addresses or model data are added. After supervisor replay, [check.py](check.py) provides `parent(report, rk04_row, pin, evidence)` and `compare(rk04_row, candidate_row, arm, active_delta)`. Pass the MLX active difference from points 5 to 6. The check validates the new precharge and retained bill before using the original CapCheck fingerprint to compare all IDs, active digest, prompt, snapshots and remaining admission fields. The helpers do not authenticate files, attest process memory or award a pass on their own.
4. A future edited restore needs independent current A and chat owner observations, a proven incoming B allocation bound, the protected future allocation, a refusal on any uncovered byte and unchanged final state for A and chat. A direct 04 result alone can establish none of these.
