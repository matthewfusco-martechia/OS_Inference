# Instrumented MLX attention and native Metal agree on the two-chunk fixture

**Pass for these synthetic bytes only.** The instrumented MLX reader on an M5 Pro produced 24 matching blocks in a 148,242,432-byte capture. Both native Metal passes from [CausalPV](../CausalPV/README.md) returned the same 20,971,520 BF16 attention values as MLX. This result establishes a common input for future kernel work. There is no first-token timing or task-quality result here.

## Question and decision rule

A native reader can match an independent formula while consuming different key data from the actual MLX reader. Would the real MLX cache and attention call on this fixture supply the same operands, contexts and packed cache values that the formula predicts?

Use a strict comparison. One changed word in any operand, context, cache plane or padding area stops advancement. Audit child, wrapper, supervisor, memory and swap evidence separately. Preserve an interrupted attempt as a hold even if some bytes are available. A matched context by itself is insufficient.

## What ran

The observation uses the [development reader at its frozen revision](https://github.com/matthewfusco-martechia/OS_Inference/blob/067d87d8d13726991de6d344d73651c9a11e52ce/Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift) with a diagnostic hook immediately after the cache update and before the existing MLX attention call. The source review removed the extra observation field and hook and recovered the pinned reader. A synthetic driver and shadow cache supplied known data. No model weights, training inputs, user prompts or evaluation cases were loaded. The [aggregate](observed.json) records the exact revision and source hashes.

Each of the two chunks introduces 2,048 rows. There are 40 query heads, eight KV heads and 128 channels per head. The first call sees 2,048 keys and the next sees 4,096. Each chunk retains its current BF16 keys and values. History uses four-bit codes with a separate scale and bias per group of 64. Capacity is 9,728 rows per KV head. Each snapshot is copied before the next update.

| Check | Observation |
|---|---|
| Native input | Concatenated queries, expanded keys and values from MLX matched all 67,108,864 native input bytes. |
| Attention output | Each native context copy matched all 41,943,040 MLX output bytes. The two native copies have separate plain and instrumented functions. |
| Cache | Codes, scales and biases for keys and values matched the target in both chunks. The retained prefix was unchanged. All spare capacity matched zero padding. |
| Native trace | The prior 2,359,296 recorded words passed the independent replay. The MLX observer exposes no equivalent internal trace. |
| Trial health | Four CPU pairs were 98–99% idle and all admission GPU readings were 0%. AC power, unchanged swap counters and successful exits were verified. |
| Process memory | Three samples gave a largest estimate of 416,908,200 bytes (397.6 MiB). This includes copied diagnostic buffers. It cannot establish a sustained model footprint. |

### Rounding check

Historical key row 2,047, group 1 distinguishes two conversion orders. The BF16 scale is 35/128 and the bias is −3. Rounding before adding the bias would change channels 65 through 127 in each of eight heads. All 504 observed values matched the result of rounding after the bias. This finding describes output bits. It does not identify compiler instructions or prove fused dispatch. The affected channels have zero query weight in this fixture, so the final contexts alone could hide the difference.

### Interrupted builds

The first build stopped during load admission when the system recorded four swap-ins. A second independent build stopped after two completed object compilations and a third start when four more swap-ins appeared. The third command has no recorded exit status. No usable program came from either attempt. No observation assigned those system events to a specific process.

After five minutes of unchanged counters the next separate build completed all 13 commands and 60 guard checks. Its six repeated C++ and Objective-C++ objects matched their originals. The linker ignored a duplicate Swift runtime search path. A separate quiet period and fresh load admission preceded the synthetic observation. It used one exclusive queue, with distinct startup and completion barriers, terminal sample, child exit and reap checks. None of the barrier times measure inference latency.

## Reproduction and limits

With Python 3.11 or later, run these commands from this directory.

```sh
python3 -I -B -S test_compare.py
python3 -I -B -S test_explain.py
python3 -I -B -S test_review.py
python3 -I -B -S review.py
```

[compare.py](compare.py) reconstructs the wire from the prior synthetic fixture. [explain.py](explain.py) checks the active and spare ranges separately, counts rounding-sensitive differences and distinguishes changed operands from changed contexts. [review.py](review.py) joins the observations directly by bytes. Its offline command regenerates the expected arrays and checks their digests against the frozen aggregate. For a separate audit, supply authenticated MLX and native captures to its review function. The original captures passed that function locally. The public reconstruction cannot independently authenticate the device or replace the private execution records.

The native fixture read expanded keys and values. It has yet to demonstrate a native packed cache writer, transfer this result to a trained model, or qualify a faster combined path. Next test exact history and live-row access with no extra current-row copy. Before timing, verify all projection roles and activation casts against the matching control. Charge data preparation, memory traffic, attention, synchronization and drain to both orders. Require a repeated net win in each order before testing tails or full requests. Keep production defaults, standard reader and MLX fallback unchanged.
