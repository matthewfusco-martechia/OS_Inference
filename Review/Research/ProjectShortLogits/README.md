# Empty query groups in the aligned follow-up

**Test dispatch size only.** The aligned [16K follow-up](../ProjectFollowUpReview/README.md)
reused 16,388 of 16,414 IDs. It missed the 300 ms first-text target at
424.071 ms. Three later observations took 665.871, 202.251 and 199.036 ms.
The instrumented outer observations charged 661.093 and 194.714 ms to
evaluating and reading one prediction. They contain no per-kernel clock.
The arithmetic below explains a source-level redundancy. It cannot
identify the cause of the 466 ms variation.

## What gets discarded

At native a21dc7f, PromptReader.swift lines 131–154 and 189–231 reuse
the same 17,664-row BF16 capacity. Each of 40 layers appends all 26 new
K/V rows. The active append totals 4,259,840 bytes. KVCacheSimple in
MLXLMCommon/KVCache.swift lines 487–535 returns active slices. The Metal
full-attention path accepts stride one in the head dimension. No forced
whole-cache conversion or reallocation is apparent. Allocation and copy
traffic inside MLX were not measured.

In mlx-swift-lm f718469, LLMModel.swift lines 25–57 hands off all 26
rows. Qwen3.swift lines 155–175 and 202–234 normalize and project every
row through the untied LM head. Only the last logit row is consumed.
There are 128,000 unnecessary final norm elements and 3,798,400 unused
BF16 logits, nominally 38.90 billion head operations. But mlx-swift
0.33.0 at 7ede4fd6 uses the vector branch below 13 rows here. Trimming
to one changes reduction strategy. Keeping 13–26 rows still launches
one 32-row NAX matrix tile per 64 output columns. See quantized.cpp
lines 89–103, 832–859, 1166–1213 and 1906–1937. Leave this path alone.

## A larger, separable redundancy

The aligned M5 Pro archive identifies macOS 27.2. The dry check verifies
the exact NAX JIT preambles occur in both the Release Cmlx.o and stock
oscilla. Backend device.cpp lines 615–627 and 978–995 still require the
actual architecture generation. The launch checks generation ≥17 with
suffix s and rejects any MLX_METAL_GPU_ARCH override. No archived trace
attests which dispatch actually ran.

For BF16 D=128, Q>8 and causal Q≤K, scaled_dot_product_attention.cpp
lines 218–264, 318–392, 412–427, 934–986 and 1589–1645 lead to the
unsplit NAX kernel on that profile. It launches one group per 64 queries
per query head. Four SIMD groups each own 16 rows. In the pinned generated
steel_attention_nax.cpp lines 1430–1545 and 1718–1797, even an entirely
empty SIMD group traverses every 32-key slab. Its empty-output return
comes after the loop. Both whole-group barriers have no shared memory
exchange. Each active SIMD group uses its own registers, MMA, row
reductions and stores.

| Case | Q, K, pitch | Causal offset | K slabs | Threads per head, original → test | Padded QK+PV work removed over 40 layers |
|---|---|---:|---:|---|---:|
| Follow-up | 26, 16,414, 17,664 | 16,388 | 513 | 128 → 64 | 430.336 billion operations |
| Fresh coding | 42, 42, 1,536 | 0 | 2 | 128 → 96 | 0.839 billion operations |

Both dispatches use the same compiled 64×32 kernel. Only the actual
threadgroup height changes from 4 to ceil(Q/16). No lane returns early.
All launched threads still execute the same barriers and causal offsets.
The count credits two operations per matrix multiply-add. It measures
logical slots, with no guarantee the compiler issues all of them.
Even if halving this work halved attention time, recovering the original
124.071 ms shortfall would require over 248.14 ms of affected time.

The default path remains unchanged. The balanced 16,384 and 32,768
fresh inputs use 2,048-row chunks, a 2,047-row final full forward and a
single logit position. No complete SIMD group is empty. Fresh replay of
16,414 IDs instead uses eight 1,824-row chunks, one 1,821-row chunk and
one token. Its partial tiles share a launch with full tiles. Reducing
that launch's height would drop valid rows. All multi-tile and single-row
shapes are outside this experiment.

## Owner procedure

From project-cycle2 with the adjacent project-interactive-check Release
products. Running stage.py without --out verifies everything in memory.
Use a fresh, private slot directly inside .build. Keep generated shader
source, vendor headers and executable local. Export only records if needed.

~~~sh
set -eu
R="$PWD/Research/ProjectShortLogits"
D="$PWD/.build/short-rows-01"
python3 -I -B -S "$R/test_probe.py" --native
python3 -I -B -S "$R/stage.py" --out "$D"
# Verify stage 0908fe62b10530ecf96557f8bd891b584aa422ea9f5f594c529418fb98c26920.
bash "$LOCK" bash "$D/build.sh"
PIN=$(python3 -I -B -S "$R/screen.py" init "$D")
echo "$PIN"
bash "$LOCK" env OS_SHORT_ROWS=1 python3 -I -B -S "$R/screen.py" run "$D" --pin "$PIN"
# Set SHA to the returned evidence value.
python3 -I -B -S "$R/screen.py" replay "$D" --pin "$PIN" --evidence "$SHA"
~~~

The [launcher](screen.py) uses the existing exclusive queue flags,
AC and swap-out checks at both boundaries, a 120-second timeout and
clock consistency checks. Replay requires only these study sources,
the pinned ProjectStandardDecode stage.py and screen.py, and
records/{plan.json,samples.json,clock.json}. The CPU tests additionally
check the aligned processes and follow16-01 summary. Only --native
inspects private Release inputs.

The [host](attention.mm) uses Safe MSL 4.1, one pipeline and a fixed
head-major Q/K/V layout with token-major output. Zero queries and
impulse-valued channels check the causal boundary and head mapping
against an independent CPU result. The mixed pass checks every output
word against the stock grid, with guards, nonfinite rejection and input
hashes. After a warm pair, measure eight pairs in AB BA BA AB BA AB AB BA
order. A command repeats one input 40 times into disjoint outputs.
These repetitions omit intermediate projections, cache updates, and
the real per-layer input distribution.

Require both shapes exact. Only the 26-row primary can qualify for a
separate paired request study. Require six of eight wins, positive median
paired savings in both orders, and median GPU batch improvements of at
least 5 ms and 10%. No release or end-to-end gain follows from this test.
Any integrated trial still needs observed routing, cache and ID parity,
stock fallback checks, original clocks and fresh controls.

## Result on the M5 Pro

[Offline replay](../../docs/prefill/project-cycle2/evidence/short-rows-01/verified.json)
matches every checked BF16 word. A positive saving means a shorter batch.

| New queries | Checked words | Pairs won | Original median, ms | Reduced grid, ms | Reduction | Median paired saving by order, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 after 16,388 | 101,171,200 | 8/8 | 58.620 | 53.816 | 8.19% | 4.877 / 4.908 |
| 42 after 0 | 163,430,400 | 7/8 | 0.337 | 0.322 | 4.55% | 0.014 / 0.016 |

**Hold.** The primary reduction of 4.804 ms falls short of both the 5 ms
absolute requirement and the 10% relative requirement. At the observed
control median, the relative test alone required 5.862 ms. The secondary
shape cannot qualify the change. Keep the original dispatch. This result
only measures the synthetic repeated batches. It gives no estimate of
reduced waiting in a real chat or on a first read.
