# One exact prompt-key coordinate per group

**Keep this at CPU feasibility.** The synthetic correction reduced squared reconstruction error, yet it also reversed the ranking of two keys. There is no measured answer, latency or device result here. The public K32/V64 reader remains the comparator.

Run from the project root with Python 3.10 or newer.

```sh
python3 -I -B -S Research/ProjectKeyCorrection/check.py
python3 -I -B -S Research/ProjectKeyCorrection/test_check.py -v
```

The first command prints deterministic JSON. The equivalent Python entry point is `runpy.run_path("Research/ProjectKeyCorrection/check.py")["analyze"]()`. Only the pinned [scalar arithmetic](../ProjectRecoveryCriteria/fit.py) and [original synthetic packer](../ProjectG32Metal/probe.py) with its adjacent stage helper are needed. No prompt, model, tokenizer or archived measurement is read.

## Hypothesis

The [coefficient experiment](../ProjectRecoveryCriteria/README.md) found that all 98 accepted synthetic groups worsened at least one coordinate. Try preserving the original affine4 fields and correcting only one component. For each 32-channel post-RoPE K group, compute absolute errors against the native FP32 reconstruction using the original rounded scale and bias. Select the lowest channel index attaining the largest FP32 absolute error. Selection sees neither queries nor responses. All values and all ordinary packed K fields stay unchanged for the same layer input.

Store one little-endian UInt32. Bit 31 marks a correction, bits 20–16 are the channel index and bits 15–0 carry its original BF16 word. Other bits must be zero. A zero word means all native coordinates were exact. Off uses no corrections. Shadow computes the words and reads stock operands. The candidate substitutes the saved BF16 value, widened exactly for native reads. The checker verifies field provenance, reserved bits, ties, signed zero, finite ranges and the original low-nibble-first words. Unsupported subnormals and overflow reject the synthetic attempt.

Only historical prompt rows qualify. The 16 prefill chunks contain fifteen groups of 2,044 input rows and one of 2,043, followed by the logits singleton. Every live row keeps its ordinary treatment. The first decoder step may read the singleton’s correction. All generated rows, including the current row, keep native behavior. The address check uses 40 layers, eight KV heads, five query heads per KV head and four groups per head.

## Synthetic result

The 160 established groups contain 5,120 coordinates. 132 groups select a correction. Each group sees eight deterministic, independently generated BF16 queries. Dot errors use a fixed FP32 tree and the original BF16 key as the target. The two prefill rows test rounding once at output and separately at product and output. Neither is assumed to represent a new physical build.

| Reconstruction | Squared error reduction | Worse coordinates | Dot error reduced | Equal | Worse |
|---|---:|---:|---:|---:|---:|
| Native FP32 | 10.7605% | 0 | 596 | 227 | 457 |
| Prefill, one rounding | 10.7845% | 0 | 595 | 227 | 458 |
| Prefill, split rounding | 10.7872% | 0 | 585 | 227 | 468 |

Two equal coordinates cancel under the query `[1, -1, 0, …]`. Stock and exact arithmetic give the first key zero. The second key scores about −0.0078. Correcting the first component alone gives the first key −0.02295 in native arithmetic, so the second key wins. The same reversal occurs on both BF16 paths. Coordinate error has a guarantee only for identical layer inputs. Later attention and hidden states can change. The fixed tree, artificial group frequencies and queries cannot establish a model error rate.

## Space and work

| Fixed geometry | Cost |
|---|---:|
| Stock K32/V64 at 33,792 rows | 1,567.50 MiB |
| Extra 5,120 bytes per row at the same pitch | 165 MiB |
| Occupied correction slots at 32,704 prompt rows | 159.6875 MiB |
| Total with a stock 2,560-row reserve | 1,851.25 MiB |
| Total with the extended 2,560-row reserve | 1,863.75 MiB |
| Nominal remainder under the 2,560 MiB KV limit using the larger reserve | 696.25 MiB |

The pitched extension allows 16 KiB alignment per layer. The last 1,088 positions of each head are inactive. The 41,861,120 group selections inspect 1,339,555,840 coordinates and add 167,444,480 logical write bytes. Reading each eligible group once per KV head per call would access 1,423,272,960 extra bytes in prefill and 10,549,002,240 across 63 decode steps. Sharing within a group of query heads, actual layer execution, cache hits and repeated loads affect physical cost. No guard pages, allocator temporaries, dense scratch or system overhead are covered by the KV remainder. No tensors at this scale are allocated here.

## Conditions before further work

1. Review the independent [dictionary key and value outcomes](../ProjectHistorySplit/README.md), [coefficient screen](../ProjectFitTrial/README.md), [scale comparison](../ProjectOrderRobustness/README.md) and [generated-history study](../ProjectGeneratedHistory/README.md) first. If a cheaper unassisted change already resolves both errors without loss, stop. A K-only dictionary loss or both [crossed decisions](../ProjectCrossHistory/README.md) following supplied history weakens this proposal. Hold for independent evidence favoring a prompt-key change. Supplied histories carry no accuracy credit.
2. A separately authorized synthetic native operand check would need the original pack, both native attention kernels, actual MLX rounding, pitched addressing, startup and singleton boundaries, query-head sharing, guard bytes, unchanged padding and unchanged off and shadow outputs. Reject a stale extension, a row beyond the historical boundary, a changed value plane on identical input, a nonfinite or an unverified read. A future profile needs a distinct identity covering the correction storage. Exclude reuse, persistence and sharing.
3. Only after separate approval could a measured screen use fresh off, shadow and candidate processes on the four previously scored [comparison cases](../ProjectFitTrial/README.md). Preserve all 64 control IDs, all 240 active planes at prompt and completion, original strict scores, first ordinary stop, correct fields and codes present anywhere. Require a correct sham from the first difference at 42, intact dictionary, correct original from 48 and intact exchange. Do not reuse downstream states across changed inputs. Require profile-specific active and correction digests, real operand differences, no hidden intervention, no swap, complete observation and all process and MLX peaks below 12 GiB. Stop at the first invalid job or loss, retain the failure and keep unattempted cases pending. No automatic expansion to additional inputs or service follows.
