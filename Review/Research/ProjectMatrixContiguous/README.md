# Physical U4 transpose for the final MPS affine diagnostic

[The first registered attempt](../../docs/prefill/project-cycle2/evidence/affine-01/data/records/events.jsonl)
produced the packed Metal control and stopped at its view guard before
issuing the candidate command. It provided no MPS arithmetic evidence.
This second and final attempt asks whether physically contiguous inputs
can reach the operation and reproduce its required words. It does not
compare speed, use the checkpoint or qualify an engine.

## One representation change

The [driver](probe.py) verifies the earlier [source](../ProjectMatrixNext/README.md)
and stage hashes before composing a new disposable executable. It leaves
the generator, seed, witnesses, Metal shader, packed comparator and
candidate mathematics unchanged. It pins the first shape's four original
input hashes and both packed output hashes from the published receipt in
the executable and replay.

For each independent synthetic weight matrix:

* Move code `w[col, k]` into physically contiguous `W[k, col]`, putting
  the even column in the low nibble. Move the two BF16 bit patterns at
  `[col, k / 64]` to `[k / 64, col]`. No arithmetic conversion occurs.
* Reconstruct every original 32-bit packed word from flat nibble
  addresses in reverse significance order. Compare all metadata words
  in the original indexing order. Check the original input hashes and
  both sets of guard regions before passing anything to MPS.
* Construct ordinary row-major NDArrays over the new buffers, with
  two leading unit dimensions. Require the matching descriptor
  dimensions, types and backing buffers. Create no transpose views.
  The framework receives BF16 X, unsigned 4-bit W, BF16 scale and
  BF16 additive minValue. It must produce FP32, followed by the same
  BF16 cast as the original candidate.
* Check every FP32 and BF16 word, including the five arithmetic and
  seam witnesses. Verify finite outputs, unchanged source and packed
  reference hashes and 256-byte guards before and after each buffer.

Run 5120→17408 then 17408→5120 for each of 2048, 2044, 2047 and 2043
synthetic rows. Every shape has independent inputs. Stop at the first
failure. No second layout, fallback operation or dtype substitution
is permitted. A control failure, rejected descriptor, encode failure,
failed completion and verified numerical discrepancy are different
outcomes. `layout_bound`, `encoded`, `submitted` and `command_completed`
refer only to observed evidence. A nonzero exit records the phase
without attributing a cause. Untested shapes stay `not_run`.
Even exact samples cannot establish the opaque backend's reduction
order for arbitrary inputs.

## Initialization and memory

The CPU does this reorder once per new synthetic matrix. The report
keeps nanoseconds for allocation including sentinel initialization,
the forward permutation, independent inverse verification, MPS class
initialization and descriptor binding. These are setup intervals in a
diagnostic. Their sum excludes input synthesis, hashing, runtime shader
compilation, device work and logging. The whole-process elapsed time
is recorded for custody. Neither interval estimates a prompt cost.
There is no timed arm comparison, throughput decision or speed claim.

For either geometry each additional payload is
`K × N / 2 + 4 × (K / 64) × N = 50,135,040` bytes, or **47.8125 MiB**.
Three extra buffers add 1,536 bytes of explicit guards. The largest
shape requests 549,066,240 bytes across 11 explicit buffers, including
both layouts, X and both FP32 and BF16 pairs. This excludes allocator
rounding, internal MPS layouts and other process memory. Duplicating
all 39 layers' gate, up and down weights adds **5.463 GiB** before
overheads. That would exceed the established engine's headroom. A
future design would need a replacement format or bounded streaming
and explicit fallback costs. No such integration is part of this test.

## Offline tests and optional owner-run diagnostic

From the research checkout, Python 3.11+ with no additional packages:

~~~sh
D="$PWD/Research/ProjectMatrixContiguous"
PB="$PWD/../inkling-native/.build-inkling/m5-backends-01/pbench"
MLX="$PWD/../qwen-prefill/.build/checkouts/mlx-swift"
python3 -I -B -S "$D/test_probe.py"
python3 -I -B -S "$D/test_probe.py" --pbench "$PB" --mlx "$MLX"
~~~

The optional arguments check the private comparator and headers in
memory. Only the owner builds and launches in the AC queue. Set OUT to
an unused absolute directory and LOCK to the existing exclusive wrapper
with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1.

~~~sh
set -eu
STAGE=$(python3 -I -B -S "$D/probe.py" stage "$OUT" --pbench "$PB" --mlx "$MLX")
test "$STAGE" = 921f48eabf341584d552abc5a18f652ddde66b60498aed685d8b97af6c0a29cb
bash "$LOCK" bash "$OUT/build.sh"
PIN=$(python3 -I -B -S "$D/probe.py" init "$OUT")
echo "$PIN"
bash "$LOCK" python3 -I -B -S "$D/probe.py" run "$OUT" --pin "$PIN"
~~~

Keep the generated sources, native artifacts and `private.stderr` local.
Archive only `records/{plan.json,events.jsonl,clock.json}` after inspection.
The returned `evidence_sha256` is the separate SHA. Offline replay uses
this folder and the unchanged `ProjectMatrixNext/{probe.py,probe.mm,control.metal}`
only.

~~~sh
python3 -I -B -S "$D/probe.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

The Python API is `replay(Path(OUT), PIN, SHA)`. A valid adverse replay
can return successfully. Check `failure`, `rows` and `all_shapes_exact`.
An unverified device, swap-out, timeout or custody error invalidates
the attempt. Preserve failures and retire the idea after this attempt.

## Result on the M5 Pro

**Retire this path.** The [second attempt](../../docs/prefill/project-cycle2/evidence/contiguous-01/verified.json)
reproduced the six pinned hashes on the 2,048 × 5,120 × 17,408 case.
The permutation, inverse, buffer checks and command completed. The
[first candidate result](../../docs/prefill/project-cycle2/evidence/contiguous-01/data/records/events.jsonl)
contained only finite outputs. The other seven shapes never ran.

| Comparison | Differences | Positions checked | Fraction different |
| --- | ---: | ---: | ---: |
| FP32 bit patterns | 35,614,124 | 35,651,584 | 99.89% |
| BF16 bit patterns | 15,435,069 | 35,651,584 | 43.29% |

The first of five controlled examples disagreed at FP32. In column zero,
the first row subtracts the weight at code 1 from that at code 0 with a
scale of −137/2048 and offset 1. The packed path rounds each affine
weight to BF16 first. Its answer is 136/2048. Exact subtraction before
that rounding would give 137/2048. The next row uses codes 14 and 15
with the same metadata and gives 137/2048 on the packed path. That
second row agreed. The receipt contains a mismatch flag for the first
example and hashes of the full outputs. It does not record the candidate
scalar, error magnitudes or the internal arithmetic. These checks
cannot identify a specific cause or rule out other matrix APIs.

Reordering alone took 59.13 ms and inverse verification took 99.76 ms.
All recorded setup intervals totaled 171.62 ms. The single process took
1.928 s including synthesis and verification. None of these intervals
measures a prompt speedup. No inference code changed.
