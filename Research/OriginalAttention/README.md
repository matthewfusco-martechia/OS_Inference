# Original Metal attention matches both MLX contexts

**The output check passed on all 20,971,520 BF16 values. Timing remains on hold.** This experiment used synthetic layer-zero inputs. It did not load a model, generate answers, or measure the speed of a request.

## What changed

The [strict service comparison](../ServiceBoundary/README.md) found 2,661,555 context differences. [Truncating the numerator](../NumeratorPrecision/README.md) left 9,206. Can the original [service helper](../RelayService/emit.py) reproduce the actual frozen MLX output using precisely the same six Q, K and V blocks? Require both native context copies to equal their corresponding MLX bytes, with every sampled guard and intermediate check preserved. One bit of context drift stops advancement. The earlier [full-precision reference failures](../AttentionFragments/README.md) remain failures under that different criterion.

The shader contains the unchanged original helper as a byte-exact prefix. It uses the relaxed matrix descriptor without the manual probability mask. Its second entry adds observations for four selected heads. Reversing the instrumentation restores the original entry. This controls the source and operands. The compiler can still choose different instructions.

| Layer-zero context | BF16 words | Strict differences | Truncated differences | Original helper differences |
| --- | ---: | ---: | ---: | ---: |
| 2,048 queries with 2,048 keys | 10,485,760 | 1,335,476 | 3,373 | 0 |
| 2,048 queries with 4,096 keys | 10,485,760 | 1,326,079 | 5,833 | 0 |

The uninstrumented and instrumented contexts both matched MLX by direct byte comparison, per-block digest, packed-word count and scalar recount. All 9,206 differences from the prior study disappeared and zero new ones appeared. The trace linked 131,072 stores, 2,816 denominator records, 256 unused slots and 1,024 reciprocals. There were no nonfinite context values.

## What remains unresolved

The trace targets heads 21, 32, 9 and 4 at four positions selected from earlier differences. This is a diagnostic sample. It provides no held-out evidence. At query row 1 the truncated model reproduces all 512 sampled BF16 words. Full FP32 and nearest-half expectations differ at 23 and six positions respectively.

[Panel replay](exact.py) uses integer arithmetic on each observed incoming carry, probability and BF16 value. Each panel has 16 keys. It tests rounding once, pairwise and serial addition with chopped coefficients, and a full-coefficient comparison. Four of the eight panels with a nonzero product matched none of the attempted rules. Ten further panels contain no nonzero product. This comparison tests explanations for the native computation. The reference supplies no internal MLX trace.

| Absolute row | Head | Channel | FP32 word steps above the BF16 midpoint | Unexplained panels |
| ---: | ---: | ---: | ---: | ---: |
| 15 | 21 | 29 | 22 | 1 |
| 16 | 32 | 77 | 38 | 1 |
| 22 | 9 | 126 | 1 | 1 |
| 2,048 | 4 | 13 | 9 | 1 |

For row 2,048 the first 2,016 keys appear only in the incoming carry. One position is just a single FP32 step above a BF16 rounding boundary. Keep the exact standard reader and fallback. Before timing, compare intermediate values against an independent implementation of the intended arithmetic, qualify the second layer and verify active state. Neither this result nor the disagreement count supports a latency or intelligence claim.

## Run history and reproduction

One M5 Pro on AC. The build completed three commands and 17 resource checks. The first verifier exited 1 before checking admission because it tried to reverse the previous probability mask on the original helper. A separate read-only replay checked the earlier mask against its own source, this helper against its actual registration and all compiler commands, guards, products and exits. Eight checks included crossed attempts, rehashed old input and modified heads. The original failure is retained. There was one build and one separate device comparison.

The comparison admitted 96–100% CPU idle and 0% GPU. Swap counters held steady. Four process samples reached 320,275,200 bytes, including diagnostic buffers. This is a sampled peak for this isolated check. Child, reap, supervisor, wrapper, review, queue postflight and both counting methods completed successfully.

From this directory run `python3 -I -B -S audit.py` and `python3 -I -B -S -m unittest discover -s .`. The [aggregate](observed.json) binds the prior study, output digests, counts and selected arithmetic checks. The public tests regenerate the source and check synthetic arithmetic and reporting. Raw device captures, build products, private launch records and model data are excluded. The public aggregate alone cannot independently reproduce a device execution.
