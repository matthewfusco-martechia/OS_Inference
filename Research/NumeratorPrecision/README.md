# Attention numerator precision on the M5 Pro

**Hold for timing.** A reversible change reduced the number of BF16 context words differing from MLX by 99.65%. The new result still missed 9,206 words, including 1,959 positions where the strict control had agreed. This is an arithmetic diagnostic on synthetic data. It measures neither model accuracy nor response time.

## Question

The [service comparison](../ServiceBoundary/README.md) found a difference at both context outputs despite agreement on the input, K/V and cache blocks. Its first four rows suggested an explanation. Does reducing the precision of the probabilities used to multiply values reproduce MLX while retaining the full FP32 normalization sum?

After the two probability shuffles, clear the low 13 fraction bits of each private FP32 input to the product. Leave attention scores, causal masks, the denominator, carry coordinates, value precision and final BF16 cast intact. This keeps the FP32 exponent range. Nearest-half conversion can give different results. [The strict implementation](../CausalPV/README.md) stays available. A single differing bit holds advancement. Neither this test nor a later reference comparison can overturn the [failed full-precision checks](../AttentionFragments/README.md).

## Observations

One 48 GiB M5 Pro on AC. Use the two identical Q, K and V sets from the original comparison, frozen in six blocks for layer zero. There are two chunks of 2,048 queries, with 2,048 and 4,096 keys respectively. Each chunk has 40 query heads, eight KV heads and 128 channels. No prompt, model, speculative decoder or cache hit was involved.

| BF16 words against MLX | First chunk | Second chunk | Total |
| --- | ---: | ---: | ---: |
| Compared | 10,485,760 | 10,485,760 | 20,971,520 |
| Strict control differences | 1,335,476 | 1,326,079 | 2,661,555 |
| Changed to match MLX | 1,332,785 | 1,321,523 | 2,654,308 |
| Newly different | 682 | 1,277 | 1,959 |
| Different on both paths | 2,691 | 4,556 | 7,247 |
| **Remaining differences** | **3,373** | **5,833** | **9,206** |

The first changed coordinate in each chunk was (15, 21, 29) and (2048, 4, 13) in zero-based absolute row, query head and channel. In total, 8,649 differences were a single adjacent step, and two differed in sign. The largest absolute difference was 0.001953125. A separate scalar recount and a packed-word comparison agreed.

Plain and instrumented contexts were identical in all 20,971,520 positions. The trace sampled heads 0, 4, 5 and 39 over the first and last 64 queries in each chunk. It verified 2,816 populated records, 256 unused records, 131,072 BF16 stores, all 2,816 denominators and 1,024 final reciprocals. A mutation test established that checking the reciprocal alone can miss a corrupted sum.

At row 1 only two keys are visible. The reduced numerator predicted all 512 sampled BF16 words on both MLX and this probe. Full FP32 and nearest-half predictions differed from those observations at 25 and 19 positions respectively. Three coordinates separated all three predictions. These observations do not identify MLX's internal instruction sequence. The first residual in head 21 is outside this trace.

## Verification and next decision

The build passed three commands and 17 resource checks. The separate execution admitted CPU idle 97–99% and GPU 0–1%. Both system swap counters held steady. Four process samples reached 324,485,864 bytes. This includes an isolated shader observer with a 67,108,864-byte input and 93,323,264-byte output. It does not estimate the memory footprint of a complete request.

Child, reap, supervisor and wrapper returned zero. The first offline scoring process exited 1 before arithmetic because its round trip compared Python tuples with JSON lists in four admission rows. A separate verifier reproduced the original review byte for byte, checked all other fields and re-read the same sealed result. No second launch. Numerical scoring and independent counting completed with the hold above.

Next, trace the original registered helper on the same operands at the first divergent heads. Check both plain and traced contexts and the intermediate carries independently. Preserve the existing rejections, standard reader and MLX fallback. No mixed-workload timing, new development default or release follows.

## Public replay

Run `python3 -I -B -S audit.py` and `python3 -I -B -S -m unittest discover -s .` in this directory. The audit pins [the aggregate](observed.json) and the preceding count file. The renderer reconstructs the isolated shader and host from public sources. The other checks cover synthetic trace records, geometry, casts, carry precision, signed values and malformed evidence. Public replay cannot regenerate the private device output. The original source review also checked the local MLX revision and generated attention source. The public renderer needs neither that checkout nor a model.
