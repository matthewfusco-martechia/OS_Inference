# One SIMD group per 32 × 32 × 16 projection step

**Question.** Can a larger Metal tensor descriptor sustain the useful
projection rate needed by the first-read target with unchanged attention?
This is one synthetic falsification test. Nothing alters a model, prompt
reader, installed shader or application.

## Comparison

Each 128-thread group computes a 64 × 64 output. Both timed kernels use
the same BF16 inputs, 8 KiB threadgroup layout, barrier, SDK cooperative
loads and stores, FP32 accumulators, transposed right operand and ordered
K16 steps. Each SIMD group owns 1,024 outputs. The Metal stages share
[one template](square.metal).

| Timed arm | Portion per SIMD group | Operation per K16 | Logical input elements per group per step |
| --- | --- | --- | ---: |
| A, rect | 16 × 64 strip | Two 16 × 32 × 16 calls | 256 left + 1,024 right |
| B, square | 32 × 32 quadrant | One 32 × 32 × 16 call | 512 left + 512 right |

The 20% reduction counts distinct input elements required by each SIMD
group. It says nothing about physical reads, bandwidth or instruction
count. The two full K16 panels are loaded once and then repeated on each
arm to test arithmetic under favorable reuse. The local SDK's
`MPPTensorOpsMatMul2dImpl.h` lines 6361–6367 admit both descriptors with
two cooperative inputs in one SIMD group. The SDK can still reject a
specific pipeline, lower it to the previous operations, or spill.
Stop on compilation failure, missing support or any FP32 difference.

The untimed third kernel retains the installed 16 × 32 helper extracted
from the two `sourcem5attnl` headers. All three methods run once against
dyadic data and once against mixed exponents. The first reference uses
exact integer arithmetic in units of 1/64. For mixed operands, the helper
must reproduce the matching digest from `collective-01/records/trials.jsonl`.
The checker recreates the CPU digest and binds both prior GPU digests.
The host poisons the entire output before each command and compares every
FP32 word upon completion. The replay verifies the archived counts and
hashes. It cannot independently reobserve device execution.

| Projection proxy | K | Threadgroups | Useful operations per command |
| --- | ---: | ---: | ---: |
| proj5120 | 5,120 | 2,048 | 85,899,345,920 |
| down17408 | 17,408 | 512 | 73,014,444,032 |

Per shape run eight reversed pairs **AB BA BA AB BA AB AB BA** on the
mixed inputs. This yields 32 timed commands and 12 validation commands,
checking 230,686,720 FP32 words. The decision clock covers completed GPU
commands including loading and storing. Host preparation, submission and
wait are recorded separately. The trial requires the 48 GiB M5 Pro,
AC at both ends, no swap-outs and a clock difference at most 500 ms.

## Decision fixed before measurement

**Stop independently at each length unless both shapes win at least six
of eight pairs, both GPU medians improve and the candidate reaches 44.66
useful TOP/s at 8K or 54.49 useful TOP/s at 32K.** With work `W` and
median rates `r` for the two shapes, compute `sum(W) / sum(W/r)`.
There are 39 full layers over the first `n−1` rows. Let
`L = 2 × (n−1) × 39 × 5120`. The K=5120 weight is
`L × (2 × 5120 + 2 × 1024 + 2 × 17408)` and the down weight is
`L × 17408`. This counts all seven projections. A multiply-add counts
as two useful operations.

These gates round up the higher projection-only rates in
`backend-budget.json` for 30% lower first-ID latency. Its earlier battery
targets and AC dictionary profiles provide planning scenarios only.
The corresponding 60% projection-only scenarios need 100–105 and
596–1,043 useful TOP/s. Passing the 30% screen would permit a separate
full operand and affine-loader trial. This study omits real weight
unpacking, activation, attention and the request. No result can promote
a route, establish device peak or claim an application speedup.

## Reproduce

Set `SQUARE` to this directory, `EVIDENCE` to the project-session
`docs/prefill/project-cycle/evidence` folder and `DEST` to a new private
scratch directory. Run from the existing pbench. Keep generated Metal
private. The coordinator holds the serial lock for build and launch,
with `OS_CORE_QUEUE=1` and `OS_LOCAL_M5_QUEUE=1`. This host never takes a
second lock. Leave failed attempts intact.

```sh
set -e
python3 -I -B -S "$SQUARE/test_square.py" --source sourcem5attnl --evidence "$EVIDENCE"
python3 -I -B -S "$SQUARE/stage.py" "$DEST" --source sourcem5attnl
bash "$DEST/build.sh"
PIN=$(python3 -I -B -S "$SQUARE/run.py" "$DEST" --init)
printf '%s\n' "$PIN"
python3 -I -B -S "$SQUARE/run.py" "$DEST" --pin "$PIN" --run
```

Expected stage SHA-256
`bba92dd86a5032d6b8d9ed104eb1842ff9a32a13a60d586eb34de4a2cc962e3e`.
Generated Metal SHA-256
`3c5ff6ae7acb1cba44aaa615ef955e214da155ad2b91759515c46ab72b06c81e`.
The registration pins the compiled binary, templates, SDK checks, control
and gate. Save its SHA-256 before running.

Replay from the three files under `DEST/records` and this checkout
without an SDK or device. Use the printed `evidence_sha256` as `HASH`.
The Python entry point is `verify(records_directory, pin, evidence=None)`.

```sh
python3 -I -B -S "$SQUARE/run.py" "$DEST" --pin "$PIN" --evidence "$HASH"
```
