# Oscilla on an AWS Apple M4

22 December 2026 · Ireland · Apple M4 with a 10-core GPU and 24 GiB unified memory · macOS 27.3 · Metal 4

**OSLO Inkling generated 13.1% faster with Oscilla Compact than with MLX on this M4.** The 32-prompt workload took 125.12 seconds on average, down from 139.83 seconds. Compact finished sooner in every one of the 64 paired comparisons. It generated each of the 4,196 scored tokens per pass identically to MLX. The target of 90 tokens/s remains open.

[Open the interactive report](report.html) to switch between the 8K and 32K results.

## OSLO Inkling 2 Mini

### Time to answer

Each profile ran twice in a fresh process. We ran the four profiles in the order shown, then reversed the order. The rates pool decode time across both passes. Total time averages both passes and includes prompt processing. The three latency columns give medians across requests.

| Profile | Decode, tok/s | Total per pass | First token | First visible text | Completion | Peak MLX allocation |
|---|---:|---:|---:|---:|---:|---:|
| MLX | 34.12 | 139.83 s | 534 ms | 3.12 s | 3.34 s | 9.59 GB |
| Oscilla Tuned | 37.12 | 129.45 s | 533 ms | 2.86 s | 3.03 s | 9.59 GB |
| **Oscilla Compact** | **38.59** | **125.12 s** | **531 ms** | **2.77 s** | **2.94 s** | **9.58 GB** |
| Compact with larger buffers | 38.49 | 125.35 s | 531 ms | 2.78 s | 2.95 s | 10.34 GB |

Most of the gain comes after the first token. Compact saved a median 296 ms to the first visible text in paired requests, and 327 ms to completion. Internal reasoning can precede visible text. One time calculation hit its 384-token cap with no visible answer on every pass. That leaves 62 paired observations for visible text and 64 for completion.

Compact ran at 38.60 and 38.59 tokens/s. Enlarging command buffers to 512 MiB and 512 operations with evaluation stride four added 0.76 GB of peak MLX allocation and gave no speed advantage. **Prefer regular Compact for the next M4 test.** The default profile and the macOS app are unchanged.

[Full measurements](full.json) · [Per-request timings](requests.json) · [Two-prompt screening runs](short.json) · [Kernel audit](audit.json)

### What matched

- All eight full runs used identical greedy output on this M4. The six native runs each dispatched 201,360 expert blocks after warm-up. The two MLX runs dispatched zero. Each process sampled 0% GPU use at the beginning, with no system swap-outs or competing inference workers detected during the runs.
- The first check against the archived M5 Pro run stopped when token 11 of the warm-up differed. Both returned the expected visible answer. We then used a fresh M4 MLX run as the exact reference and kept the [cross-device comparison](cross-device.json) separate.
- The M4 and the M5 Pro reference agreed on complete token sequences for 17 of 32 requests. They produced identical visible text for 28 of the 31 requests that returned text. The differences were an explanation, an email and a plan. On all 28 prompts with fixed answers, the two systems returned the same visible result or both reached the cap. Both scored 25/28 by exact string matching. Two misses were spaces after commas and one was the capped calculation. The four free-form answers had no reference score.
- Hardware, macOS and execution settings may all affect the comparison. This test does not isolate the cause of the differences between devices. The M5 Pro emitted 4,396 scored tokens per pass. Its timings are in the [earlier local study](../inkling/throughput/README.md).
- The [ten additional questions](answers.json) scored 10/10 for MLX, Compact and Compact with larger buffers. All three generated the same 1,159 tokens. All ten visible answers matched the M5 Pro, even though only six whole token sequences matched it. These questions were used in earlier testing, so this measures regression on known examples.
- In a [separate rerun](extended.json) with a 1,536-token allowance, all three paths reproduced the original 384-token prefix and answered **01:22** correctly, stopping after 435 tokens. The original capped measurement remains in the main results.

These tests cover standalone text generation with the drafter disabled, one request at a time, greedy decoding and full cache precision. They cannot establish equivalence on arbitrary tasks, sampling, vision or app interactions.

### Why the 90 tokens/s target remains open

The [Metal memory test](bandwidth.json) measured 109.73 and 109.28 GB/s for sequential reads on this M4. The same probe measured 260.68 and 257.45 GB/s on the [M5 Pro](../inkling/throughput/bandwidth.json). Each trial dispatched eight passes over a 512 MiB buffer using random input. Each figure is the median of the final eight of ten trials. This makes bandwidth a plausible constraint. The probe cannot measure the model’s actual memory traffic or establish a hardware limit.

The experiment used the same 8,900,222,485 bytes of OSLO text weights and the same Release executable in every M4 configuration. The two shards from [the pinned OSLO checkpoint](https://huggingface.co/Oscilla/OSLO-Inkling-2-Mini-MLX-2bit-3bit/tree/6ad95e90e04085830e30ac34e3564772a7e5438b) passed SHA-256 verification. The MLX comparison uses the vMLX Swift iterator. Oscilla uses its native generation session and selected Metal kernels inside the vMLX graph. This measures runtime changes for a fixed compressed model. It does not compare with the original 18.93 GB checkpoint.

## Qwen3-14B retrieval

Both engines ran the same 4-bit model with a 4× YaRN context configuration. Each row uses one prompt with eight station codes in a specified order. We varied the precision of the key and value cache. Each 8K trial included 8,192 input tokens and 64 predictions. Each 32K trial included 32,704 input tokens and 64 predictions.

| Context | Engine | Cache | Correct positions | First token | Decode, tok/s | Time for 64 predictions | Estimated peak resident memory |
|---|---|---|---:|---:|---:|---:|---:|
| 8K | MLX | 4-bit | 8/8 | 72.04 s | 10.88 | 77.83 s | 9.42 GiB |
| 8K | Oscilla | 4-bit | 8/8 | 88.37 s | 11.33 | 93.93 s | 9.34 GiB |
| 8K | MLX | BF16 | 8/8 | 71.66 s | 10.68 | 77.56 s | 10.82 GiB |
| 8K | Oscilla | BF16 | 8/8 | 71.69 s | 10.75 | 77.55 s | 10.22 GiB |
| 32K | MLX | 4-bit | 7/8 | 381.86 s | 7.96 | 389.77 s | 11.74 GiB |
| 32K | Oscilla | 4-bit | 7/8 | 383.84 s | 8.80 | 391.00 s | 10.51 GiB |
| 32K | MLX | BF16 | 6/8 | 381.59 s | 7.41 | 390.10 s | 16.97 GiB |
| 32K | Oscilla | BF16 | 6/8 | 380.81 s | 7.48 | 389.24 s | 13.93 GiB |

The 64-prediction time is the measured first-token time plus 63 divided by decode speed. It includes forced predictions after the natural stop marker. We score the visible answer before the stop. Qwen memory figures use the sampled resident working set including mapped weights. Inkling’s peak MLX allocation uses a different measure.

- **8K.** All configurations retrieved all eight codes in order. The BF16 engines emitted identical 64-token sequences. With a 4-bit cache, the engines matched through the stop marker. The four differences occurred after it. Compressed Oscilla generated 4.1% faster than compressed MLX, but took 16.32 seconds longer to produce its first token.
- **32K with 4-bit cache.** Each engine retrieved seven codes in the correct positions. Oscilla repeated the fourth answer in position one. MLX repeated it in position two. Oscilla used 1.23 GiB less resident memory and decoded 10.5% faster, but took 1.98 seconds longer to produce its first token. The fixed 64-prediction workload finished about 1.23 seconds later on Oscilla.
- **32K with BF16 cache.** Oscilla scored 6/8 and MLX scored 6/8. Both produced identical 64-token sequences. Compared with its own BF16 run, Oscilla saved 3.42 GiB using the compressed cache.
- **Test limits.** The [two Metal attention implementations](attention.txt) produced identical intermediate values at nine synthetic lengths through 131,072 positions. This checks a single layer. Only 8K and 32K were tested with the full Qwen model on the M4. The 32K runs use the extended configuration, which differs from the earlier Mac test with the unscaled configuration.

There was no measured swap-out activity during these Qwen runs. The Qwen monitor sampled 98–99% GPU use before launch. After every model exited, one device query still showed 99% while a second query showed 0%. The readings cannot establish whether other GPU work was present. There is only one observation per configuration. The connection to the local controller dropped between the 8K BF16 tests. The active command finished and its output was retrieved. The remaining tests executed serially on AWS. These figures are preliminary and should be replicated across more prompts and both run orders.

**Next engineering check.** Profile how the 4-bit prompt reader unpacks previous cache rows and processes each 2,048-token chunk. The measured first-token gap changed substantially between the two context lengths. A breakdown of that work can distinguish its cost from startup and kernel compilation. Repeat the retrieval measurements with fresh codes and answer orders before changing defaults.

## Where the two workstreams meet

The shared benchmark queue ran one model process at a time on the M4. Both studies compare native Oscilla with MLX on the same device and inputs. Each uses a separate release build with its own model adapter. Inkling’s expert kernels apply to its routed model. Qwen’s long-context changes apply to the dense Qwen3 engine.

| Check | Result |
|---|---|
| Git integration | A temporary merge of `main` at `563f23e` and `codex/inkling-native` at `b0c346f` produced no file conflicts. Both branches had five commits since `48dbbbd`. Neither branch was changed by the preview. |
| Combined native code | The Qwen engine, checkpoint loader, Metal backend and Inkling generation scheduler compiled and linked on the M4. The C++ scheduling checks and nine offline benchmark checks passed. |
| Swift integration | A single process loaded the real Qwen3-14B checkpoint, compiled its Metal pipelines and verified 40 layers and two weight shards. The same process exercised the Inkling callback interface with a synthetic stop token. |
| Open work | Run both real models end to end from the same Release build, including switching between them and repeated requests. Test the app’s first visible response, memory and output before changing defaults. |

The [integration log](integration.txt) includes two compiler warnings in existing code. One concerns the older Metal fast-math setting. The other concerns passing a generic Swift value as raw bytes. The preview did not build or install Oscilla, change the production engine, or combine the two MLX dependency trees.

### Reproducing the comparison

The [Inkling test harness](../../Apps/InklingBench/README.md) records the actual Metal operations and validates the complete generated sequence. In the same build environment, use the 32-prompt fixture and place MLX first to capture a reference on the target machine.

```sh
a=paired-route-q-q81-compact-depth
b="$a-buffer512-stride4"
python3 -I scripts/inkling_kernels.py "$OUT" \
  --candidate "$BINARY" --suite tests/fixtures/inkling-combined.json \
  mlx tuned "$a" "$b" "$b" "$a" tuned mlx
python3 -I scripts/inkling_results.py "$OUT" \
  --suite tests/fixtures/inkling-combined.json --reference "$OUT/0-mlx.jsonl"
```

Use an empty output path, the standalone checkpoint as `OSCILLA_MODEL_DIR` and the matching release binary. The Qwen diagnostics used the main checkout at `563f23e`, the aligned [Qwen3-14B 4-bit snapshot](https://huggingface.co/mlx-community/Qwen3-14B-4bit/tree/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4), the extended configuration made by `scripts/long_context.py --make-profile`, and tokenizers 0.22.2. Qwen tests used seed zero, the default MLX wired-memory policy and a two-GiB system swap-out guard. The [measurements](qwen.json) include source and checkpoint revisions, file hashes, prompt hashes, answer IDs and memory estimates.

```sh
/usr/bin/lockf -k /private/tmp/oscilla-heavy-inference.lock \
  python3 -I -B scripts/long_context.py --engine "$ENGINE" --total "$TOTAL" \
  --seed 0 --max-swapout-gib 2 --max-seconds 750 --output "$OUTPUT"
```

Set `OSCILLA_MODEL_DIR` to the extended directory. Use a fresh output path per measurement. The engine names are `mlx`, `oscilla`, `mlx-q4` and `oscilla-q4`. The total context settings are 8256 and 32768.
