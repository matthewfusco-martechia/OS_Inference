# Full-reduction device tensor screen

This isolated study asks whether Apple Metal Performance Primitives can schedule an entire BF16 matrix reduction more efficiently than the packed NAX implementation while preserving each FP32 result. There is no application, model, cache or release change. The prototype runs one feed-forward block at a time on a 48 GiB M5 Pro.

## Design

* The installed control uses 32 groups of rows. Each independently decodes the same group-64 affine4 coefficients, stages two 64 × 64 padded BF16 tiles and performs ordered K16 reductions. At 8K the control uses two packed projections and MLX's compiled SwiGLU. At 32K the control already fuses them. Both use packed down.
* The candidate converts each packed weight once per invocation. It preserves the vector loader's FP32 scale and bias expression and BF16 conversion. Four SIMD groups give ordinary device tensors to a single MPP reduction per projection with dynamic descriptor K, transposed right operand and FP32 cooperative destination. The compiler owns traversal and staging. Gate and up share the left view. Their outputs stay in registers through the same intermediate BF16 casts and precise exponential as the fused control. The last tile starts up to five rows earlier and stores only its own original rows.
* The **primary block** feeds this activation into the unchanged packed down. A separate **all** comparison repeats the entire block using full-K MPP down. The **producer** and **down** timings isolate the two halves. Both down paths take a real SwiGLU output. No test uses a random input directly into down.
* For each paired producer the new route reduces explicit conversions from 5,704,253,440 to 178,257,920. Codes, scales and biases occupy 95.625 MiB. The transient BF16 matrices add 340 MiB of writes and contain 10.625 GiB of logical operand reads if each of the 32 row tiles reads its complete right operand once. Down adds 170 MiB of writes in the exploratory arm. Left reads can rise if the compiler cannot reuse the view. The command dependency between conversion and consumption also costs time. These source counts cannot predict DRAM transactions or peak footprint.

[Temporary expansion with generic MLX multiplication](../../docs/prefill/m5-first-read/README.md) slowed both full reads, despite small isolated wins. [All 12 dense down cases](../../docs/prefill/low-precision/README.md) previously changed words. [Square tiles](../ProjectSquare/README.md) tested repeated short scratch reductions. Here the kernel changes the reduction scheduling and fuses activation on full-width inputs. It retains the control's relaxed-precision descriptor flag for BF16 sources. MPP does not guarantee the same internal reduction order. A single changed FP32 word rejects that branch, even when rounding hides it in BF16.

## Registered trial

Use the installed private pbench with its two frozen source directories, lib objects, headers, bundles, Xcode and Metal 32023. The generator constructs the reader from the pinned repository loader. Its source manifest should hash to `2f3383fa0ae7e8af1851bafb5f4fe3d297bc7fd7783125283eb1a943dde867ed`. No generated MLX headers enter this repository.

Run the CPU tests from the checkout. The optional `--parent` argument points to pbench and checks the control sources in memory.

```sh
AD="$PWD/Research/ProjectDeviceMatrix"
python3 -I -B -S "$AD/test_probe.py"
```

Only the queue owner may build and run. Under the existing exclusive lock on AC with both `OS_CORE_QUEUE=1` and `OS_LOCAL_M5_QUEUE=1` exported, change to pbench, retain the absolute AD, and set OUT to a fresh folder. Keep PIN separately before the run. The stage and run both reject reused destinations.

```sh
python3 -I -B -S "$AD/probe.py" stage .
bash devicematrix/build.sh
PIN=$(python3 -I -B -S "$AD/probe.py" register . "$OUT")
echo "$PIN"
OSCILLA_MODEL_DIR=../qwen/profile python3 -I -B -S "$AD/probe.py" run . "$OUT" --pin "$PIN"
python3 -I -B -S "$AD/probe.py" replay "$OUT" --pin "$PIN"
```

The CPU replay accepts `--evidence SHA256` for the resulting receipt. Retain all three files under OUT/records. The plan pins study source, staged Swift and shell files, four SDK headers, linked objects and the executable. Replay needs only this folder, the records and these four files from commit `01a0414048b0570fffa15e1a3ffe4c2cdedfa523`.

* `Research/ProjectAdjacent/sources.py` supplies the 22 object identities by literal extraction.
* `scripts/first_read/M5UnifiedPairBench.swift` supplies the original checkpoint reader.
* `docs/prefill/metal-core/kernels/matrix.jsonl` fixes the weight hashes, seeded input bytes and historical producer outputs.
* `Research/ProjectBlockBudget/report.json` supplies the older AC profile and historical thresholds.

## Rejection and interpretation

Run layers 0, 19 and 38 on the actual checkpoint at widths 2048, 2047, 2044 and 2043 with the archived seeded normal BF16 inputs. The expansion comparison uses every coefficient of each projection. The audit compares all FP32 results to the packed helper's existing FP32 store specialization and checks that its BF16 cast matches MLX. Each candidate also has to match the finite BF16 reference in audit and timing mode. The CPU compares all output bytes including signed zeros. The mismatch arrays list expansion errors in gate, up and down order. Producer errors give gate FP32, up FP32, activation in audit and timing mode. Down errors give FP32, BF16 in audit and timing mode. An inexact branch gets no timings and cannot qualify. Unsupported inputs decline before graph creation. Eight decline cases run per shape.

Each comparison warms one pair, then measures AB BA BA AB. Synchronized host time starts before graph construction, includes conversion for every candidate call and ends after GPU completion. Both outputs remain live until the pair finishes. No explicit synchronization separates stages inside a block. The recorded MLX peak increments exclude other process memory. Check AC and the global swap-out delta at the endpoints. Reject any positive delta, inconsistent clock or run longer than 360 seconds. These controls do not certify continuous power, memory safety at model scale or token quality.

Weight the four-sample medians by 3 full plus one tail at 8K and 15 full plus one tail at 32K for each layer. For the primary block require exactness, 4 of 6 shape wins including 2 of 3 full-width wins, and at least **3% estimated whole-wait saving at both lengths**. The estimate multiplies the block saving by exclusive FFN command time divided by the profiled prompt window. Also report the command union sensitivity. Exploratory timings cannot substitute for a failed primary.

| Historical planning quantity | 8,192 | 32,704 |
| --- | ---: | ---: |
| AC clean / profiled seconds | 8.395 / 8.647 | 46.975 / 44.965 |
| Exclusive FFN seconds | 5.787 | 21.823 |
| Minimum block saving for this screen | 4.483% | 6.181% |
| Required whole FFN speedup for historical 30% target | 1.57× | 2.21× |
| Required whole FFN speedup for historical 60% target | 6.21× | impossible in this model |

The last two rows use the [previous union model and fixed targets](../ProjectBlockBudget/README.md). Even eliminating gate, up and activation entirely removes at most 3.956 / 8.647 or 14.941 / 44.965 of those profiled seconds under a fixed remainder. A fresh-read 60% goal therefore needs gains elsewhere. This trial can only justify a guarded whole-request comparison. That follow-up must use fresh controls on matched power, exact output IDs and active KV, unchanged scoring, no swap-outs and a sampled process peak below 12 GiB. The probe neither grants integration nor establishes a new throughput limit.
