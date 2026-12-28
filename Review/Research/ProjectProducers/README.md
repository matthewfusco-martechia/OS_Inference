# Two dedicated affine4 producer groups

One isolated Apple M5 Pro screen for Qwen3-14B. The prior [full-K](../ProjectDeviceMatrix/evidence/mtx-02/README.md), [palette](../ProjectPalette/evidence/pal-01/README.md) and [two-stream](../ProjectDualStream/evidence/dual-01/README.md) probes retained exact words and failed their timing gates. This screen keeps each packed projection on one stream and changes who unpacks the next tile.

## Mechanism and bounds

The control has four 32-lane SIMD groups. Each group both computes 16 output rows and decodes weights into threadgroup memory after its matrix work. The candidate uses 192 threads. Groups 0–3 still perform all ordered K16 NAX updates. Groups 4 and 5 each load 32 whole 64-coefficient affine groups. In fused gate/up they load the first and second matrices respectively. A loader fetches eight packed words and one BF16 scale and bias per lane. This halves the number of logical metadata loads from 128 to 64 pairs per panel. It saves 256 source bytes out of 2,560 packed-weight bytes including duplicate metadata. Cache behavior and actual DRAM traffic are unknown.

The prologue fills panel 0 and fetches panel 1. During step i the loaders store panel i+1 in the opposite bank and fetch i+2 when present. All six groups cross the original barrier before the banks exchange roles. The original vectorized affine decoder, two 64 × 72 BF16 banks (18 KiB), M/N traversal, activation prefetches, tail clamps, FP32 accumulator order and BF16 epilogue remain in place. Producers exit only after the last barrier. Extra live lanes, register pressure or serialized SIMD execution can outweigh any overlap. There is no extra device tensor in the timed operation.

The [AC profiles](../ProjectBlockBudget/README.md) attribute 5.787 of 8.647 s and 21.823 of 44.965 s exclusively to FFN commands. A 3% request proxy needs 4.483% and 6.181% less block time. Prior small-operand arithmetic rates with all costs hidden and all overlap credited to FFN modeled 6.36% and 2.47% **request** savings. Those rates are sensitivity examples. They establish neither hardware limits nor a new first-read timing. The longer case is less promising. This single mechanism cannot explain a 60% improvement at both lengths.

## Frozen decision

* Use real checkpoint layers 0, 19 and 38 and seeded synthetic BF16 inputs. The 8K route uses separate packed gate and up with compiled SwiGLU at 2048/2047 rows. The 32K route uses fused packed gate/up/SwiGLU at 2044/2043. Both use packed down. The primary comparison changes all three products, named `all`. The producer alone, down alone and producer with stock down (`block`) are diagnostic only.
* Require exact coefficient expansion, all FP32 projection accumulators, activation and down BF16 output words at every shape. The archived MLX input, reference and weight digests must match. Reject invalid guards, malformed measurements, interrupted clocks, missing pairs or swap-outs. One warm AB pair then AB BA BA AB per role gives 480 checked outputs. A failed precheck suppresses timing for that branch and disqualifies **both** lengths. A measured mismatch stops the run.
* Time from graph construction through GPU completion including packing access and synchronization. Use the median of the four measured times per arm and shape. Weight full and tail medians 3 to 1 or 15 to 1 across the three layers. Compare the sums. Recompute independently within AB and BA using both observations of each arm in each order.
* After study-wide correctness, each length can qualify alone. Require primary savings of at least 4.49% at 8K or 6.19% at 32K, at least 3% on the exclusive AC proxy, both order sums improved, at least four of six shape wins including two of three full shapes, and positive MLX peak increments with no higher candidate maximum on any primary shape including warmups. Retire a failing length. `advance_lengths` lists only those eligible for a separate first-read trial. No alternate kernel or selection after seeing results.
* This microbenchmark cannot establish physical process memory, TTFT, all predictions or active state. Any next trial needs matched clean, zero-reuse requests in reversed orders, separate exact ID and active KV audits against the same arithmetic profile, a process footprint under 12 GiB and no swap-outs. The AC proxy comes from earlier group-64 history runs. No K32/V64 result is implied.

## Reproduce

From the research checkout, use Python 3 standard library only. Without `--parent` the private source comparison is skipped. The optional path checks all staged files in memory.

```sh
D="$PWD/Research/ProjectProducers"
python3 -I -B -S "$D/test_probe.py" --parent "$PBENCH"
```

Only the coordinator builds and launches, inside the exclusive AC queue with both `OS_CORE_QUEUE=1` and `OS_LOCAL_M5_QUEUE=1` exported. Use the same frozen private pbench as palette, an absolute D and a fresh absolute OUT. The staged directory must be absent. Probe timeout is 360 seconds. The equivalent palette run took about 24 seconds excluding build.

```sh
set -eu
cd "$PBENCH"
test "$(python3 -I -B -S "$D/probe.py" stage .)" = 976783f14c2f24bca5dbd45a41c48c631f6e3306894ba42636d2d6eab402d44e
bash producersprobe/build.sh
PIN=$(python3 -I -B -S "$D/probe.py" register . "$OUT")
echo "$PIN"
OSCILLA_MODEL_DIR=../qwen/profile python3 -I -B -S "$D/probe.py" run . "$OUT" --pin "$PIN"
```

Preserve the printed registration pin and the run's `evidence_sha256` separately. Publish only `records/{plan.json,clock.json,samples.jsonl}` after inspection. Replay those three files without model access. It accepts the same `replay(out,pin,evidence=None)` call as palette.

```sh
python3 -I -B -S "$D/probe.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
```

The driver SHA-256 is `23ea6543010c94e50c908f66c02493fbfee836568a389e10ac94894c9e17e8f8`. The generated Metal helpers in `ProducerSource.swift` hash to `545590ab95ba2260debefdcaac680088ef194dd7aef914effa5a524b8f6aad11`. The plan binds the two prior drivers, Swift adapter, unchanged controls, 22 object hashes, SDK headers, generated source and new executable. Offline dependencies are `ProjectPalette/{probe.py,Palette.swift}`, the [original driver and its four dependencies](../ProjectDeviceMatrix/README.md) and `ProjectDeviceMatrix/evidence/mtx-02/records/samples.jsonl`.
