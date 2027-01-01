# Native and MLX-source attention agree at the sampled steps

**All 2,816 populated records matched bit for bit.** The [original helper](../OriginalAttention/README.md) and an independently compiled copy of the upstream MLX Metal source also produced the same output as the [saved MLX run](../ServiceBoundary/README.md) on all 20,971,520 BF16 context values. This clears a diagnostic discrepancy on fixed synthetic operands. It gives no speed or answer-quality result.

## Why compare intermediate values?

In the previous experiment, four of eight nonzero 16-key panel updates resisted the proposed arithmetic explanations. Final BF16 rounding can hide differences, including a change near a rounding boundary. We kept the same Q, K and V bytes, chunk boundaries, heads, query positions and fields. Any difference in an output, a position, a sampled calculation or the unused slots would hold this comparison.

| Check | Extent | Differences |
| --- | ---: | ---: |
| First context against saved MLX | 2,048 queries × 40 heads × 128 channels | 0 |
| Second context against saved MLX | 2,048 queries with 4,096 keys | 0 |
| Plain versus observed output on each path | 20,971,520 BF16 values per path | 0 |
| First and second partial sums | 720,896 32-bit words | 0 |
| Normalized values linked to stores | 131,072 32-bit words | 0 |
| Entire record region including tags and unused slots | 2,359,296 32-bit words | 0 |

The rows overlap. There were 1,886,464 occupied words including position tags. The reconstructed path reproduced all four disputed updates exactly. The simplified arithmetic rules still fail on those updates. Both implementations share hardware and compiler behavior. Their agreement does not identify the internal rounding rule.

## How the reference was built

The actual MLX run provided only the two output blocks. For the internal comparison, we independently rebuilt the non-split BF16 attention source used to construct an MLX kernel. Its plain function body and common helpers were preserved. A separate instrumented entry wrote a trace. The inverse source transformation restored the original construction byte for byte. The [aggregate](observed.json) records the input, source, shader and host digests.

Both kernels used Metal 4.0 with fast math disabled and a macOS 26.2 deployment target. The rebuilt path used 64 query rows, 32 keys, head dimension 128, a 32 by 4 threadgroup, six explicit Boolean function constants and a 152-byte parameter buffer. The instrumented path alone used output slot 9. Runtime MLX can choose different compiler settings, specializations and dispatches. We did not capture its internal operations.

We observed the first and last 64 rows of both chunks on heads 21, 32, 9 and 4. Each sampled query has two current slabs and a preceding slab when available. The missing 256 slots retained their fill value. Earlier keys outside this window appear only through the incoming state. The four selected positions came from earlier failures. They are unsuitable for an independent generalization claim.

## Device and decision

One M5 Pro on AC. The build finished three commands with 17 resource checks. An additional empty-log check failed. The retained log contained seven unused constants in the upstream generated header. Independent inspection checked every warning and the two empty logs. There was no recompile. Prior to admission, 56 system swap-ins restarted the passive five-minute window. After the new window passed, admission recorded 95–100% idle CPU and 0% GPU. Swap counters held steady during the run. The highest of three process samples was 313,541,352 bytes. This covers the isolated comparison including diagnostic buffers.

Child, reap, supervisor, wrapper, replay, queue check and both independent counts succeeded. Preserve the earlier [strict arithmetic failures](../AttentionFragments/README.md). Next verify all layer-zero cache and output blocks in the integrated serial path, the hidden-state links, and a second layer on freshly derived operands. Timing, model access and promotion remain outside this result. Keep the standard reader and fallback available.

## Recheck the evidence

Run `python3 -I -B -S audit.py` and `python3 -I -B -S -m unittest discover -s .` here. The audit checks both published records and derives coverage from positions. [The comparator](compare.py) accepts two full output buffers and two MLX contexts in memory, verifies the plain and instrumented contexts and compares tagged records word by word. Synthetic tests include reordered positions, early writes, nonfinite fields and a signed-zero difference. The public package omits raw captures, the upstream generated Metal source, binaries and private launch records. It cannot reproduce hardware measurements by itself.
