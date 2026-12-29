# Fresh K32/V64 restoration controls

This isolated host establishes five fresh controls before any future work on
restoring K32 histories. It links the [RestoreCap](../ProjectRestoreCap/README.md)
service with the [SharedKeys](../ProjectSharedKeys/README.md) cache format and
attention arithmetic. The host cannot save or load a prefix. The G64 archive
format has no authority over these histories. The new execution name is
`qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-k32v64-fresh-controls-v1`.

## Reproduce the source

Run from the research root. The first test uses only the public stagers and
registered plans. The second renders and checks the original source inventory,
compares the K32 files to the separate SharedKeys stage and tests tampering in
a disposable directory. Neither test compiles or runs the reader.

~~~sh
D=Research/ProjectRestoreKeys
P=../project-admission
python3 -I -B -S "$D/test_stage.py"
python3 -I -B -S "$D/test_stage.py" --parent "$P" --combined ../project-combined
python3 -I -B -S "$D/stage.py" --parent "$P" | shasum -a 256
~~~

| Identity | SHA-256 or revision |
|---|---|
| Admission source | `888664cc3d97e8681d0f29c0c21ce7994b4ffa1b` |
| rc-32704-01 plan | `dd3ff30752c55c6cfa1bd6b0347f5146a3a009fb99eb4805762fa5fd9a4cb8c6` |
| sharedk32-32704-01 plan | `fa760845b26f0cd2973295c24fe7affea58c45d1d073fe5d5b90bcf7ebfca847` |
| RestoreCap stage | `2ced01d02605878e36f0fef0b5f0be12411ee856f4b6ed0cb1e21b090b8b67d8` |
| SharedKeys stage | `cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1` |
| RestoreKeys stage.py | `f4d1972e64201ba200ae97f6b6c197b910d946c263cd2cc48adc0b3d8f5b3edf` |
| Rendered source tree | `cc8318f7d9ac781040506f08f4edbf2a1625cd6dd3d955415831441bf362a591` |
| RestoreKeys stage.json including final LF | `c1420dd74bf8052e8847af1667aa04bd3a6ff8ac7a5cf4fe848f24af2d9ff1c3` |
| Canonical Release inventory including final LF | `322c7186e8e97793b08a15c0334066ad659a7c46b63793a18cc44d05f6fbe6d0` |

For the coordinator only, use a new absolute private slot `S` and the approved
absolute Release root `XCODE` under the existing exclusive queue.

~~~sh
umask 077
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S"
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check
bash "$S/scripts/project/build.sh" "$XCODE" service serial
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check-build
~~~

Build only the outer slot. Preserve its `parent-cap` copy for verification.
`stage(parent,out)`, `check(parent,out)` and `build_receipt(parent,out)` follow the
RestoreChunkMarks interface. `BIN` is `.build/project/service`. The unchanged build
script checks all 20 Release objects before and after link. `validate_build`
also requires the registered Release inventory and exact rc-32704-01
`ArchiveIO.cpp.o` and `Checkpoint.mm.o`. The executable and the new
`Engine.cpp.o`, `MetalBackend.mm.o`, `ProjectBudget.cpp.o` and `ProjectPrefix.cpp.o`
must all have distinct new identities. Bind the resulting `build-inputs.json`
in a new supervised registration. Digest differences alone cannot attest a build.

## Contract for the supervisor

Each slot gets a fresh process and exactly one turn. Supply arguments
`FIXTURE_DIR 32704 service 32704-service-NN ACTION` to the outer `project-probe`.
The supervisor enforces order, plan identity, exclusive execution, health,
deadlines, run accounting and retention of failures. The host verifies matching
slot and action and the pinned fixture manifest before loading the reader.

| NN | ACTION | Slot | Prompt + forced predictions | Observer sequence |
|---|---|---|---|---|
| 00 | fresh-a | 0 | 32,704 + 64 | 0 1 4 7 12 13 |
| 01 | fresh-b | 1 | 32,704 + 64 | 0 1 8 9 12 13 |
| 02 | fresh-edited-a | 0 | 32,704 + 64 | 0 1 4 7 12 13 |
| 03 | fresh-edited-b | 1 | 32,704 + 64 | 0 1 8 9 12 13 |
| 04 | fresh-chat | 2 | 2,048 + 256 | 0 1 5 6 12 13 |

Require `OS_PROJECT_RESTORE_KEYS=1`, `OS_PROJECT_RESTORE_SERVICE=1`,
`OS_PROJECT_SERVICE_PLAN` set to the new registration digest,
`OS_CORE_QUEUE=1`, `OS_LOCAL_M5_QUEUE=1`, `OS_REQUIRE_POWER=1`,
`OSCILLA_MODEL_DIR` and the original private `OS_RESTORE_PHASE_FD` protocol.
Leave archive, fit, tile, chunk marks, timing-only and architecture overrides
unset. No key is read. All five jobs preserve the initial MLX cache limit.
The 192 MiB limit in the parent receipt applies only to loaded jobs, which
this host rejects. The original stdout and phase observer are intact. Expect
`fit=false`, `boundary=0`, `disk={}`, one accepted admission and one served
turn with zero shared, reused and prefix rows. The supervisor should retain
entry-relative token clocks, both post-service phases and process elapsed time.

## What to check

* Verify the exact original prompt digests on all five slots. Require all 64
  IDs and active cache digests on 00 and 01 to match the fresh
  `sharedk32-32704-01` controls. A and B keep the same 30,660 public IDs and
  2,044-token private suffixes. Slots 02 and 03 replace only ID position
  16,352 in the public region. Evaluate their answers independently.
* The private ticket uses A's first 2,048 IDs. It is unscored. It differs
  from SharedKeys' 160-token chat. All lengths route through ProjectLayer
  with live BF16 prompt rows, then historical affine4 groups of 32 for keys
  and 64 for values. The old G64 short path used different live-row behavior.
  The G64 comparison cannot isolate a group-size effect on this ticket.
* Each eight-head layer uses per-head plane widths 64, 8, 8, 64, 4, 4 bytes.
  All 240 allocations use a 512-row pitch multiple for 16 KiB alignment.
  The final prediction has no active cache row. A or B requires 1,593,786,880
  active bytes, 1,593,835,520 allocated, and 1,718,353,920 with chat reserve.
  The ticket uses 112,017,920 active bytes and its full 124,518,400-byte reserve.
  Verify the final private snapshot against the corresponding cache digest.
  Those figures exclude model and transient process memory.

This study grants no archive, reuse, timing or release qualification. Future
restoration needs separate K32 archive lengths, authenticated layout binding
and equivalent fresh controls for every slot.
