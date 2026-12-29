# One collective per affine4 panel

This isolated M5 Pro screen asks whether one 64-row, 64-column, 64-term operation can beat the installed BF16 K16 loop without changing FP32 results. A pass only justifies reviewing a future reader experiment. All application, checkpoint, KV and dispatch defaults remain unchanged.

## Mechanism

The [control](../ProjectMixedOperands/README.md) issues eight 16×32×16 calls per SIMD group on each 64-term panel. Our [kernel](panel.metal) issues one 64×64×64 MPP operation across all four groups, unconditionally. This lets the compiler schedule device reads of A, reuse of shared weights and reduction within an entire panel. Losing the original activation prefetch is a real risk. Source calls do not measure instruction count.

* Keep the original affine4 group-64 loader, swizzle, 128 threads, two 64×72 BF16 banks, next-panel fetch and fences. Ordinary input A is a read-only device view with strides 1,K. Transposed B is a read-only threadgroup view with strides 1,72. A cooperative FP32 destination spans all ascending K64 calls. No additional weight image or scratch array.
* A short final tile reads the last 64 valid rows and recomputes at most five earlier rows. Stores are clipped to the original output ownership, including diagnostic stores.
* At 8K, gate and up remain separate with the original compiled activation. At 32K, the original fused loader places gate and up in opposite 32-column halves. Following the last weight fence, the candidate rounds both to BF16 in the dead bank. One extra barrier per fused output tile precedes the original precise exponential, rounded sigmoid, product and BF16 output. The relay writes and reads 8 KiB each way across 10,862,592 tiles for the 39-layer estimate. These are logical shared accesses. No DRAM or occupancy inference.
* The [K16 scratch collective](../../docs/prefill/project-profile/collective.md), [dense full-K conversion](../ProjectDeviceMatrix/README.md), [rolling prefetch](../ProjectPromptOverlap/README.md) and [one-group N-width change](../ProjectMixedOperands/README.md) used different inputs or reduction scopes. The pinned public SDK's MPPTensorOpsMatMul2dImpl.h lines 6320–6396 distinguish cooperative input restrictions. Lines 8880–8888 cover device BF16 × threadgroup BF16 with cooperative FP32 output. Neither the API nor static checks promise the original K16 rounding sequence.

A [CPU check](proof.py) rejects a general byte shortcut. Valid BF16 affine scale −137/2048 and bias 1 decode codes 1 and 15 to 1912/2048 and −7/2048. The first reduced numerator 239 cannot fit a signed byte under power-of-two scaling. Three positives and one negative in a 2×2 submatrix defeat unsigned storage with factored row and column signs. Complete the group rows with codes 0 and 15. This rules out that universal lossless recoding. Its prevalence in any checkpoint is unknown.

## Stop conditions

1. Before Swift opens the checkpoint, compare the [K16 reference and K64 candidate](witness.metal) at 64, 128 and 192 terms on each of two deterministic fixtures. Verify 24,576 FP32 positions and every BF16 cast. Require the first integer fixture's CPU digest and finite, byte-identical outputs on both. The second includes large and small terms whose ordered K16 sums can differ from regrouping. These checks observe K64 boundaries only.
2. Check all seven roles, layers 0,19,38 and widths 2048,2047,2044,2043. Use real affine4 weights, seeded synthetic BF16 inputs and actual activation into down. Require all 84 ordered FP32 products, every BF16 forward against the MLX oracle and the original input and output anchors. Signed zero counts. Reject on any mismatch, unsupported call, missing shape, timeout, non-AC endpoint, swap-out or identity drift.
3. Measure graph creation through GPU synchronization including unpack, activation and relay. The primary bundle covers all seven roles. FFN-only numbers are exploratory. After one warmup pair, order is AB BA BA AB with A the control. The score weights full and tail rows 3:1 or 15:1 across three layers. Require both lengths to clear the threshold, both orders faster, at least four wins of six per length including two of three full widths, no increased per-shape maximum MLX growth and no below-nominal readings.

The [frozen estimate](../ProjectFreshArchitecture/README.md) transfers 6.675 / 27.112 exclusive projection seconds onto 8.255 / 45.091 second AC-02 means. A 3% modeled improvement requires **3.72% / 4.99%** off the projection bundles, approximately 32.84 / 32.77 padded TOP/s. The [joint 60% target](../ProjectSpeedFrontier/README.md) against the original reader requires 65.70 / 65.16 useful TOP/s for the combined projection and attention work if measured residual time stays fixed. Even if all other costs vanished, dividing those operations by the full target time gives 57.61 / 58.50 useful TOP/s. No hardware peak is assumed. Before any transfer, require separate whole-reader comparisons with exact 64 IDs, all active prompt and final state words, original scores, zero reuse, measured waits and full memory checks. Keep stock on unsupported profiles. Never replay a touched cache.

## Offline and single-use commands

From the research root use Python standard library only. The optional parent check reads four frozen Swift source files in memory.

~~~sh
D="$PWD/Research/ProjectDeviceMatrixPlan"
python3 -I -B -S "$D/test_probe.py" -v
python3 -I -B -S "$D/test_view.py" -v
python3 -I -B -S "$D/test_probe.py" --parent "$PB" -v
~~~

Only the coordinator runs these next commands inside the exclusive AC queue lock with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE already set to 1. Use the same absolute pbench root PB, Release dependencies, SDK (Metal 32023), Qwen3-14B profile and M5 Pro 48 GiB as operand-01. Set OUT to a fresh absolute destination. Keep generated source and stderr private. The process timeout is 360 seconds. The launcher hashes the checkpoint outside synchronized operator timings before and after successful execution.

~~~sh
set -eu
cd "$PB"
test "$(python3 -I -B -S "$D/probe.py" stage .)" = 522ed978ec042b61a602fe6a388ba5ce7088fde9d4d9e71e368ea4604256be86
bash matrixplan/build.sh
PIN=$(python3 -I -B -S "$D/probe.py" register . "$OUT")
echo "$PIN"
OSCILLA_MODEL_DIR=../qwen/profile python3 -I -B -S "$D/probe.py" run . "$OUT" --pin "$PIN"
~~~

Keep the registration and evidence hashes independently. A complete pilot has exactly plan.json, samples.jsonl and clock.json under records. An interrupted native attempt leaves just plan and samples. For that case use stopped in place of replay, omitting --evidence only on initial stopped receipt creation. An empty or partial stream yields no timing estimates. Retain any prelaunch failure separately. A present invalid clock always fails replay. Never retry an output slot.

~~~sh
python3 -I -B -S "$D/probe.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
python3 -I -B -S "$D/view.py" "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

Both modules provide replay(out,pin,evidence). The driver also provides stopped(out,pin,evidence). The [offline view](view.py) independently rechecks the primary record hashes before rendering observed bundle results and conditional savings. The [Amdahl](../ProjectAmdahl/README.md) sensitivity holds nonprojection time fixed, assigning overlap to projections in the inclusive case only. It computes estimated wait as current AC-02 mean minus transferred projection seconds times the fractional measured bundle saving. Gap compares this scenario to 0.7 or 0.4 times the original mean. Negative savings remain visible. This cannot establish first-token speed, quality, memory bounds or release eligibility.

Driver SHA-256 fddb4c1d56f8e459df027024c1a7c390a01e0424c68ba74e2ef65356838b25cd. Derived PlannedSource.swift SHA-256 2ca08c0d08075e463da0b21090a84f0051460cfeba7da9fc908bf011edc8b122. Replay uses the pinned ProjectMixedOperands chain and published AC-02 references. It needs neither the SDK nor local model inputs.
