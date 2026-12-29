# Rolling activation prefetch for the seven M5 projections

## Decision after the M5 Pro screen

Keep the original activation schedule. In the [registered comparison](../../docs/prefill/project-cycle2/evidence/rolling-01/verified.json), rolling the loads passed 84 FP32 and 1,200 BF16 checks but lost every measured shape in both lengths. The maximum net allocation increase was unchanged in each arm. The 17.45 second process ran on AC with zero swap-outs.

| Shape group | Original | Rolling | Change | Original first | Rolling first | Shape wins |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 174.72 ms | 191.01 ms | +9.32% | +8.32% | +10.13% | 0/6 |
| 32K | 695.23 ms | 757.57 ms | +8.97% | +8.66% | +9.27% | 0/6 |

Each duration represents the measured projection bundle weighted by the number of chunks. The test uses synthetic activations and real checkpoint weights. It cannot establish register occupancy or whole-request latency. Both orders lost time, so no follow-up on the full reader is justified for this schedule. The original experiment design follows.

**One isolated operator test.** The 8,192-token m5extended and 32,704-token m5attnl controls both stage a second 64-channel activation block before the first ordered product on the current block. This study asks whether a shorter live range and more even distribution of loads can improve real-weight service time. It makes no change to any reader.

## Mechanism and prior work

In both packed helpers and the long fused gate/up helper, each SIMD group owns 16 output rows and consumes four consecutive K16 activation sections. For each section, two NAX updates at j=0,2 both need the same activation. The generator moves the next load for this section to immediately **after** the second update. It overwrites just that section if another K64 iteration exists. Six other ordered updates, the existing weight store and the barrier precede the next use. The last iteration issues no activation prefetch.

The control and rolling schedule keep the same group of 128 threads, two 64 × 72 BF16 shared weight panels, affine4 codes and coefficient operations, K16 order, FP32 accumulator updates, tail clamps, output stores, activation rounding and grid order. Source-level activation storage drops from 64 to 32 BF16 words per lane. The difference is 8 KiB per group across lanes. The two shared weight panels still occupy 18 KiB. No extra tensor, weight layout, pass over the model or asynchronous stream is needed.

This changes the lifetime of the **left** operand. [Alternating banks](../../scripts/first_read/m5_core_stage.py) retained both activation arrays. [Dedicated producers](../ProjectProducers/README.md), [word masks](../ProjectWordDecode/README.md) and [panel locality](../ProjectPanelLocality/README.md) targeted the packed right operand. [Two streams](../ProjectDualStream/README.md) overlapped independent work. None establishes whether compiler scheduling or activation pressure limits this loop. The compiler can already shorten lifetimes, discard the final load or move loads back up. The replacement could expose latency by reducing lookahead. Only a measured difference justifies further work.

## What the test can resolve

[budget.py](budget.py) simulates all 640 or 2,176 ordered updates per SIMD group and independently enumerates every activation lane in a symbolic K16 section for all four widths. It checks clamping, coverage, alignment relative to aligned input bases and the last K64 bounds. It rejects a refill before the second consumer or after the final block. It makes no prediction about hardware register allocation or floating-point results.

For each layer and chunk the seven products cover 26,112 threadgroups and 2,580,480 K64 steps. The long paired 32-channel gate/up grid has the same combined count as two independent 64-column grids. Omitting one unused source read per group across 39 layers corresponds to 33,369,882,624 or 133,479,530,496 logical bytes at the two lengths. This includes duplicate tile reads and clamped rows. It is 1.002% of activation loads as written. Physical traffic saved may be zero. Even if equal-cost activation reads alone occupied the entire exclusive projection interval, dropping that last read alone would save 0.81% / 0.60% of current request time. A qualifying result needs a broader effect on execution.

The [AC-02](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) means and the [earlier command intervals](../ProjectFreshArchitecture/README.md) give the following sensitivities. The exclusive estimate assigns overlap to other stages and scales the earlier dictionary intervals to current request time. The 3% screen uses current as denominator. The 30% and 60% goals use the original means.

| Input | Original → current, s | Exclusive projections, s | Stage cut for 3% of current | Required speedup for 30% | Required speedup for 60% |
|---|---:|---:|---:|---:|---:|
| 8,192 | 10.320 → 8.255 | 6.675 | 3.72% | 1.18× | 2.62× |
| 32,704 | 54.256 → 45.091 | 27.112 | 4.99% | 1.36× | 7.28× |

Pricing the padded work at [prior hot helper rates](../ProjectArithmeticRates/README.md) while hiding all other projection costs would save 1.51–2.67% / 2.02–3.31% of current TTFT, depending on overlap attribution. These rates were observed on repeated small inputs. They do not establish peak throughput. The 60% goal has no support from this mechanism alone.

## Locked comparison

* A calls the original packed and fused Swift adapters. B uses identically shaped adapters with distinct JIT names and the rolling helpers. Keep the short Q and long O on the plain order and the other projections on the local vector path. Use separate short gate/up and compiled SwiGLU, long fused gate/up/SwiGLU and dependent down. Q, O, K and V use the same synthetic input as their earlier operator controls. No attention connects them here.
* Use layers 0, 19 and 38 from the registered checkpoint and reproducible synthetic BF16 activations at widths 2048/2047 and 2044/2043. Require archived input, weight and reference hashes. Require all eight guard denials per shape, 84 complete FP32 product-array comparisons, BF16 casts against MLX, the independent long fusion check and 1,200 complete timed or warm BF16 array comparisons. Byte comparisons include signed zero. Diagnostics are separate launches.
* The seven-role bundle is primary. A second FFN-only series is descriptive. For each shape and group warm AB then measure AB BA BA AB from graph creation through GPU synchronization. Both outputs survive the pair. Copy and check after timing. Warm timings capture first use of each timed kernel. Measured pairs exclude those warmups, model loading and receipt validation. The clock measures synchronized host service.
* Reject any missing row, wrong order, changed source, unsupported path, numerical error, timing interruption, swap-out or MLX growth observation below nominal retained outputs. After global checks, each length separately needs its stage cut above, at least 3% projected saving, lower weighted time in both orders, at least 4/6 shape wins including 2/3 full widths, and no larger primary peak MLX increment in any shape including warmups. Weight medians of four measurements 3:1 or 15:1 for full and tail per layer. Keep all failures and retire a failing length without alternate selection.
* There is no fallback substitution inside the comparison. A declined or failed candidate ends the attempt. The existing readers stay unchanged. A pass can justify considering a separate opt-in whole-request experiment only. Require actual route counters, unchanged control and fallback before any state mutation, identical complete IDs and active KV, unchanged quality scoring including failures, both orders, under 12 GiB process footprint and zero swap-outs. No reader authorization follows from the operator result.

## Reproduce

From the research checkout, use Python 3 standard library. The optional parent argument only reads the two pinned Swift source directories and generates all staged text in memory. Offline dependencies are the [panel comparator](../ProjectPanelLocality/README.md) and its pinned dependencies, including the archived AC and mtx-02 proofs. No SDK, model files or generated headers are needed for offline replay.

~~~sh
D="$PWD/Research/ProjectPromptOverlap"
python3 -I -B -S "$D/test_probe.py"
python3 -I -B -S "$D/budget.py"
python3 -I -B -S "$D/test_probe.py" --parent "$PBENCH"
~~~

Only the coordinator stages, builds and runs inside the exclusive AC queue. Use the original 48 GiB Apple M5 Pro pbench, its 22 pinned objects, pinned Metal SDK, release bundles and the AC-02 checkpoint. Keep both existing queue flags OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1 under the lock. Supply a fresh absolute OUT. The promptoverlap stage directory must be absent. The native timeout is 360 seconds excluding build and model hashing.

~~~sh
set -eu
cd "$PBENCH"
test "$(python3 -I -B -S "$D/probe.py" stage .)" = 3ce653a5d3b49fbc865f5f8b8f8232a658243dcde8166ae20decce43fbea245a
bash promptoverlap/build.sh
PIN=$(python3 -I -B -S "$D/probe.py" register . "$OUT")
echo "$PIN"
OSCILLA_MODEL_DIR=../qwen/profile python3 -I -B -S "$D/probe.py" run . "$OUT" --pin "$PIN"
~~~

Preserve PIN and the printed evidence_sha256 separately. Retain the output directory on interruption. The driver refuses a reused samples file. Only a complete three-file records directory can produce a verified result. Keep the generated private source, binaries and dependencies outside any report.

~~~sh
python3 -I -B -S "$D/probe.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
~~~

The Python API is `replay(out,pin,evidence=None)`. Driver SHA-256 is `dc440e4a33b1df0ffbf63dbb62d565989a66b2b00ab13619b4d4aac1f1b9d158`. The generated OverlapSource.swift SHA-256 is `56ebe52b3a0ff9912271ea5f81077c0a2bfd62b3b7ec4e43816d3caf1fb7c044`.
