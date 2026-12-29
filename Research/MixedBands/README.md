# Adjacent-band numerical experiment, 8K only

**Disabled.** This is a synthetic operator source, with no reader changes,
device entry point in Python, admission decision or timing. Its first
question is whether the two different jobs can share one Metal grid and
still reproduce every observed word.

Run from a Research subfolder in the reviewed checkout with Python 3.10+.
For an out-of-tree review append `--repo PATH_TO_REVIEWED_ROOT` to each command.

~~~sh
python3 -I -B -S stage.py
python3 -I -B -S check.py
python3 -I -B -S test_grid_stage.py -v
~~~

The registered dry source SHA-256 is
`8fe81663fdcbe118800d0c83ed5810706bbc1ec9ce76efb29ea1eabf68b418a0`.
The generated child identifies its source with
`045174b03d3d095c854870c62f5e5b389eca8f464d9f69604bd43caee98200b2`.
Dry rendering calls only pinned public generators in memory. It never
looks for the external generated header.

## Numerical question

Use the original SerialBands synthetic tensors, 5,120 hidden channels,
17,408 gate/up channels, affine4 G64 history at pitch 9,728, live BF16
rows and the same causal diagonal. Test (past, qL) = (6144,2047) first,
then (2048,2048) and (4096,2048).

* U keeps full causal MLX SDPA and the original packed projections. S keeps
  the standalone short attention and serial projection wrappers.
* M shares S's first standalone attention. O, residual and RMSNorm first
  prepare its own 512 rows at local origin zero. One mixed grid writes
  **both** packed products for those rows and the next band's attention.
  M consumes only these live products and passes that attention to its next
  band. Repeat three times. Finish band 3 with its ordinary serial projections
  and require the pending value to be empty. Join S and M independently.
  U's data is used only for validation. The auxiliary mixed dispatch changes
  gate/up stores to FP32. No auxiliary value feeds M.
* [Body.metal.in](Body.metal.in) calls the exact GridContract owner function
  once per thread using group-uniform inputs. Each grid has 320 attention,
  2,176 gate and 2,176 up groups. All 128 threads take the same helper
  branch. Preserve global Q tile and head, full qL/kL and strided Q with
  head-major K/V. Only the attention store subtracts baseTile. The packed
  helper receives explicit local projection block coordinates even though
  its formal tid is annotated. Its body may only consult tid.x and tid.y.
  Never pass the later attention's ragged 511 to the earlier 512-row product.
* Define a single 18 KiB projection scratch array at kernel scope. The
  register-resident attention branch never aliases it. Preserve all internal
  helper barriers, including the two packed bank barriers, and the original
  K16 and causal K32 operations. Poison each owned rectangle with infinity
  and place -13 canaries on trailing rows before a group-wide device-memory
  barrier. After both branches reconverge, all threads reach one final
  barrier before lane zero records ownership. No group waits for another.
* [stage.py](stage.py) scopes attention's NAX types in a separate namespace,
  retains the pointer traits they use and hoists system includes. The short
  helper body and packed vector source are unchanged. Mixed input preparation
  disables blanket contiguous copies. [Exchange.swift.in](Exchange.swift.in)
  checks the Q and K/V layout, all packed and activation strides, extents,
  alignment, disjoint materialized host spans, stage identity and handoff.
  The local synthetic input order fixes each role. Host spans cannot attest
  to driver allocation identities or independently certify a production lease.

Require 48 canonical events in order. Compare S and M separately to U on
509,524,992 BF16 boundary words, 276,779,008 auxiliary FP32 totals per arm,
all casts and both joined tensors. Require real FP32-only bits for each
product and the full-versus-band count partition. Of those auxiliary totals,
160,432,128 come from M's separate mixed FP32 gate/up variant. In each mixed
variant, compare 23,587,840 next-attention BF16 words to U. All six canary
vectors per wave, finite checks, owner digests, shapes and counts must agree.
Each of 42,048 groups per variant writes seven salted UInt32 owner fields.
The CPU undoes the shape, base and precision salt and authenticates their
little-endian stream against the pinned per-wave grid oracle.

These checks cover the logical ownership map and returned words. They
cannot observe every physical read, every internal carry, compiler resource
allocation, or guarantee simultaneous progress. The separate FP32 stores
can induce different compilation. Poison, fences, auditing, extra evaluations,
owner stores and S/M seed sharing make this unsuitable for timing.

## Coordinator handoff only

An external supervisor must authenticate its own source, current integrated
revision, cutover, kit, toolchain, physical source paths, all predecessors
and build and live exits. Pass actual independent registration, terminal
and outer-status tuples for the short attention gate and the 8K serial
band. The latter must bind the former, its successful build exit, private
numerical manifest 7243fa0f… and equivalent public 8d4ab097… manifest.
The independently checked C++ GridContract stream must hash to
`50450784a26191e88fe13487dbc3bd5f40c1571f4212176fa67ac9286792e343`
and exit successfully. Plain tuples and callbacks are not attestations.

~~~python
# Inside a future approved source supervisor only.
s = runpy.run_path(str(folder / "stage.py"))
files = s["compose"](dry_pin, short_slot, serial_slot, (grid_sha, grid_rc),
                     verify_short, verify_serial, read_pbench)
# After independent authentication of complete or partial records and real exits.
c = runpy.run_path(str(folder / "check.py"))
result = c["replay"](stdout_bytes, dry_pin, stdout_sha, child_rc, outer_rc)
~~~

verify_serial takes (8192, registration, terminal, outer_rc). verify_short
takes the three slot fields. Only the original pbench name
`sourcem5fused/M5PackedSource.swift` is accepted by the reader callback.
The exact af309b26… bytes must also pass packed_check. Preserve original
compiler flags, all 22 objects, three bundle copies, all inventory pins
and a fresh isolated output directory. No parent files may be modified.
Require the original exclusive queue, 48 GiB M5 Pro, AC, no swap, 180 s
child deadline, coverage, group exit, empty stderr and both observed memory
peaks below 12 GiB. The child requires OS_MIXED_BAND_GATE=1 and all three
original queue flags. Do not set the short, serial or long operator flags.
No flag grants permission. Unknown outer status cannot pass. For provisional
review with outer=1 the sole outstanding issue must be “outer guard”.

Stop on unsupported inputs, compile refusal, any guard failure, missing
evidence or mismatch. Preserve the spent attempt. Keep the existing
reader unchanged even on a synthetic match. No compile, command submission,
timing, real checkpoint, score or cache equivalence is established here.
