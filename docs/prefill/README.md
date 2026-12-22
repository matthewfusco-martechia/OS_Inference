# Qwen3 prompt processing on an AWS M4

22 December 2026 · AWS Ireland · 24 GiB Apple M4 with a 10-core GPU · macOS 27.3

[Interactive report](report.html) · [Grouped results](first-reads.json) · [Split results](columns.json) · [Validation](checks.json) · [Reproduction](reproduce.md)

## First read of a new document

**Grouping projections cut the mean wait for Qwen3-14B by 28.6% at 8K and 21.8% at 32K.** Each document began with an empty prompt cache. Both experimental paths matched the original engine on all 256 forced predictions. They also repeated its errors. The 30–50% goal remains open.

| Input tokens | Original | Split columns | Grouped | Saved with grouping | 30% target | Max sampled GiB, same order |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 71.76 s | 55.75 s | **51.24 s** | 20.51 s (28.6%) | 50.23 s | 9.35 / 10.09 / 12.20 |
| 32,704 | 382.05 s | 325.96 s | **298.75 s** | 83.30 s (21.8%) | 267.43 s | 10.55 / 10.99 / 13.97 |

At 8K the grouped path would need to save another **1.01 s** on average to reach 30%. At 32K it would need another **31.32 s**. Splitting columns alone saved 22.3% and 14.7% respectively, with a smaller increase in memory. The same four control measurements are used in both comparisons.

| Size | Document | Original | Grouped | Less waiting | Identical predictions | Correct positions, all paths |
|---|---|---:|---:|---:|---:|---:|
| 8K | Dictionary | 71.76 s | 50.80 s | 29.2% | 64/64 | 8/8 |
| 8K | Maintenance log | 71.76 s | 51.68 s | 28.0% | 64/64 | 3/8 |
| 32K | Dictionary | 382.03 s | 298.92 s | 21.8% | 64/64 | 7/8 |
| 32K | Maintenance log | 382.06 s | 298.58 s | 21.8% | 64/64 | 5/8 |

### What each path does

* The reference uses the packed Qwen3-14B 4-bit prompt reader from `563f23e`. The model has 40 layers. We used 4× YaRN, a balanced 2,048-token chunk limit and an affine 4-bit K/V cache with group size 64. All three paths retain the original weights and native Metal decoder.
* The column split in `9a5f633` uses Accelerate on the CPU for a subset of output columns while MLX on the GPU computes the rest. Both start with the same BF16 data after dequantization. CPU matrix multiplication widens those values to FP32, then rounds the result to BF16. Each device calculates complete dot products. The share depends on the matrix shape.
* The grouped path combines the projection work for four chunks and keeps attention at the original boundaries. That preserves which history rows are quantized. It schedules key and value work alongside the query projection, then starts projecting earlier attention rows on the CPU as the GPU processes later ones. The last layer stays lazy because a nonfinal chunk only needs its keys and values. We verified 195 split projections and 39 overlapping attention calls at 8K, and 780 and 156 at 32K.
* One additional 8K screen combined buffer reuse, sharing an activation cast and different CPU partition sizes. It took 55.59 s on the dictionary document versus 50.80 s with the grouped path, with 64/64 identical predictions. We left that variant out. One combined screen cannot isolate the cost of the individual changes.

Use `--kv-bits 4 --grouped-prefill` or `--kv-bits 4 --split-prefill` in the benchmark command. The session options are `splitPrefill: .grouped` and `.columns`. Both require the extended Qwen3-14B profile on Apple Silicon. Grouping requires a fresh input with an eligible width and a multiple of four chunks. Other inputs can still use the column split where supported. The default remains `.off`. No app integration or change to OSLO Inkling is included.

### How much quality did the checks cover?

* The prompts placed eight six-digit station codes at the same relative depths. The dictionary task preserved the original records. The maintenance logs used new codes and request orders among unrelated ticket numbers. The three paths each placed **23 of 32 codes** correctly, 15/16 in dictionary entries and 8/16 in logs. We compared all 64 greedy predictions per input, including tokens after the first stop, and checked each visible answer separately.
* In a separate programming test, the same diagnostic build with grouping on and off produced identical digests over **330,301,440 active cache bytes per prompt**. The first question used all 7,168 input tokens. The edit reused 5,376 tokens in the optimized session and used a fresh reference. Both versions matched all 128 forced predictions. Neither returned the requested number alone. The first response was still explaining the function after 64 tokens. On the edit both returned 2400 instead of 88.
* We reran the same two questions allowing up to 512 tokens and stopping at end of sequence. All 171 predictions across both responses matched. Both reached the correct first result, 76, after an explanation despite the number-only instruction. The edited answer remained 2400. Both cache digests again matched their controls. These runs check length sensitivity on the same tasks and count separately from the new document measurements.
* The column-only build matched 120/120 predictions on five meeting questions. Both versions got four right. A separate instrumented 4,096-token maintenance log found zero differing BF16 bit patterns across 8,013,358,080 values from 390 column-split projections. This last check covers the column-only path.
* Both release builds passed the default-path coding, file chat, streaming, context rejection and cache replay checks. These short regressions do not exercise grouping. The grouped build passed the standalone Accelerate matrix and buffer checks. The AWS Command Line Tools image lacked the Metal compiler and XCTest required by the standard suite. The separate root SwiftPM native build passed. No full Xcode suite, 4B regression or packaged app timing was run.

### Measurement limits and next decision

We timed the engine from prepared token IDs in an initialized session through the first generated token. We excluded startup, loading the model, tokenization and networking. The OS could retain mapped weight pages. These are new documents in fresh processes, with no reusable prompt tokens. We ran one inference job at a time on the existing AWS M4. The pre-run GPU counter sometimes reported high utilization between jobs, so we cannot establish idle hardware from that counter. The sampled peak estimates include mapped weights. No swap-outs were observed.

Two synthetic documents at each length, one observation per path per input, give a small paired comparison. The order varied for the column split. The grouped runs came after the controls. There is no estimate of sustained performance under load or broad model equivalence.

**Keep grouping opt-in.** It used more memory and missed the target. The next 32K experiment should focus on attention over long histories. In [isolated attention measurements](attention.txt) a 2,044-row query took 13 ms with 2,044 keys and 392 ms with 32,704 keys. Splitting that call alone did little. Measure the cost of unpacking and reading each growing prefix before changing the attention kernel. Preserve the original mask, quantization boundaries and active-cache checks, and repeat the paired test with randomized run order and more natural documents.

---

## Earlier experiment with temporary BF16 projections

[Earlier trial data](trials.json)

The goal was to reduce time to first token by 30–50% without changing the predictions. **The best change in this earlier screen saved 4.8% at 8K and 3.5% at 32K.** It leaves the model on disk unchanged. It uses more working memory, and it remains an opt-in experiment.

| Input tokens | Original | Candidate | Saved | 30% target | Peak GiB, original → candidate | Codes correct, both | Same predictions |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 72.09 s | 68.64 s | 3.45 s | 50.46 s | 9.35 → 9.96 | 8/8 | 64/64 |
| 32,704 | 382.04 s | 368.74 s | 13.30 s | 267.43 s | 10.55 → 10.89 | 7/8 | 64/64 |

The first 32K code should have been 175308. Both engines repeated the fourth code, 348129. Both got the other seven right. The 8K answer was exactly correct on all paths. The test forces 64 predictions, so it can detect differences even after the first stop token. These are comparisons with the original Oscilla engine. They do not establish identical predictions with MLX, other chips, or other tasks.

The original interactive report showed 88.37 s at 8K. A fresh rerun of the same executable took 83.38 s before any code change. The comparable rebuilt control took 72.09 s. The mapped weights took longer to become resident on the first two runs. For example, after roughly seven seconds the new stock run had about 3.8 GB of mapped, wired data, compared with 5.4 GB for the paired control. This supports a file cache effect, without isolating the cause. We use the paired control throughout. At 32K the original measurement was 383.84 s.

All first-read measurements in the table used a new process, an already initialized session, no prompt cache hits, identical prompt IDs, and the same memory monitor. The controls ran first. The timer excludes launching the process, initializing the session, tokenizing the input and networking. Memory estimates are sampled, so a higher or lower total may reflect the sampling time. None of the first-read runs paged out to swap.

## Where the time goes

The Qwen3-14B prompt reader uses MLX to process the prompt. A 4-bit weight projection typically computes activations directly from the compressed matrix. For large inputs we found a small benefit from temporarily unpacking the current projection to BF16 and using a dense matrix multiply. The long-prompt setting is available as `--dense-prefill` or `densePrefill: true`. It uses the packed path for short forwards under 1,024 positions, skips the vocabulary matrix and keeps the same native Metal token generation. It is restricted to the tested 40-layer Qwen3-14B layout. The cache and stored weights remain 4-bit in this study.

| 8K change tested separately | First token | Estimated peak GiB | Same predictions | Decision |
|---|---:|---:|---:|---|
| Original 2,048-token ceiling | 72.09 s | 9.35 | Reference | Default |
| 4,096-token ceiling | 71.97 s | 9.88 | 60/64 | Reject. The answer matched, four predictions after stop changed. |
| Unpack only earlier cache rows | 71.81 s | 9.57 | 64/64 | Reject. The saving was below half a second. |
| Temporary BF16 projections | 68.64 s | 9.96 | 64/64 | Keep optional, test under memory pressure. |

The [isolated matrix timings](projections.txt) help explain the modest improvement. With 2,048 inputs, one 5,120-to-17,408 projection took 108.11 ms packed and 102.04 ms with a temporary BF16 matrix. The opposite direction took 108.30 and 102.10 ms. The BF16 results matched on all four matrix shapes. Converting to FP16 changed values on every shape, so that option was discarded. These synthetic measurements are a guide to where time is spent. They cannot establish the duration of a complete model pass by themselves.

## Independent questions about shared text

The normal chat interface appends turns to history. The new `askIndependent` call starts a new conversation in the same session, without appending a previous response. It compares actual token IDs and reuses only complete matching chunks with the same boundaries. If an edit lands inside a chunk, the engine rereads that whole chunk at the original precision. It drops the reuse plan on a failed generation, a changed chunk width, or a normal continuation that has changed the cache layout. The original balanced chunk plan and final token for sampling are preserved.

The independent pilot uses the extended Qwen3 4-bit cache with 4× YaRN and group size 64. It keeps no second persistent copy of the weights, cache or prompt. Reuse requires one live session. Requests in another process start from scratch. The previous API for ordinary chat and the production app are unchanged.

### Three independent 8K requests

For this separate test, we ran the candidate in one session, then ran fresh controls in reverse order. Each pair uses exactly the same tokenized prompt. The candidate has both temporary BF16 projections and aligned prefix reuse enabled. It reads the first document in full. The second request changes four station codes and their requested order. The third request asks for those same records in a different order.

| Request | Identical prefix | Reused | Full read | Candidate | Less waiting | Correct on both | Same predictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| First request | 0 | 0 | 71.77 s | 68.26 s | 4.9% | 8/8 | 64/64 |
| Partial edit | 4,652 | 4,096 | 71.77 s | 36.24 s | 49.5% | 6/8 | 64/64 |
| New question order | 8,156 | 6,144 | 71.77 s | 18.75 s | 73.9% | 7/8 | 64/64 |
| **Total** | | | **215.30 s** | **123.25 s** | **42.8%** | **21/24** | **192/192** |

The total uses unrounded measurements. It adds the waits for the first token and excludes generation after that token. Including generation of all 64 predictions per request, the summed in-engine time was about 232.01 s for fresh controls and 139.94 s for the shared session, a 39.7% reduction. That second figure uses first-token time plus 63 inter-token intervals per request. It measures the forced benchmark, which can run past the end of the visible answer.

In the edited prompt, both paths omitted the seventh code, leaving the last two positions incorrect. In the reordered prompt, both used the sixth code at the first position. The score is sensitive to the chosen records and order. The original 8/8 result was one sample. Even exact prediction parity on this set cannot guarantee that other inputs will behave identically.

The two repeat gains include the effect of the faster projection and of skipping work. A fresh process for each request is appropriate when testing independent questions that previously started new conversations. Ordinary chat already reuses history. The test does not measure a speedup over that existing chat feature.

### Two independent 32K requests

We began with the edited records and asked a second question using the original records. Of 32,704 input tokens, 18,624 matched before the first change. Balanced prefill divides the first 32,703 positions into 16 chunks with a maximum width of 2,044. The candidate kept nine complete chunks, or 18,396 positions, and reread the remainder.

| Request | Reused | Full read | Candidate | Less waiting | Correct on both | Same predictions |
|---|---:|---:|---:|---:|---:|---:|
| First request | 0 | 382.06 s | 368.32 s | 3.6% | 8/8 | 64/64 |
| Revised records and order | 18,396 | 382.04 s | 192.74 s | 49.6% | 7/8 | 64/64 |
| **Total** | | **764.11 s** | **561.06 s** | **26.6%** | **15/16** | **128/128** |

The revised request uses the same prompt as the original 32K control in the first-read table. We reuse that measurement as its reference. That control included process footprint sampling. The two-request session and the fresh edited control used lighter system sampling. Including all forced predictions, the estimated total inside the engine fell from 778.46 to 575.36 seconds. Any timing claim should be checked across more sessions before rollout.

## Quality and limits

- The three 8K and two 32K prompt pairs matched on all **320 forced predictions** and returned **36 of 40** codes in the right positions in each arm. Some records and questions recur across lengths. This is a small regression study.
- Five meeting prompts matched on **120 of 120** predictions and **4 of 5** correct answers. Both paths gave 14:55 for a meeting starting at 14:20 and lasting 45 minutes. The correct end time was 15:05. Reuse fell to zero on an early edit, a changed chunk width and a short request.
- The standard coding probe matched pinned MLX for all 128 predictions. File chat, streaming, cache growth, exact follow-up replay and over-limit rejection passed. The coding probe used the default BF16 cache and exercises a short prompt. It does not test the large-matrix path.
- The default repository check could not build its Metal targets on the Command Line Tools image. The system lacks the standalone Metal compiler and XCTest. A second root package build passed using SwiftPM’s alternative native build system with the pinned dependencies. That backend is deprecated. We ran the release probes against Qwen3-14B separately. We did not run a full Xcode suite, the 4B regression or an end-to-end macOS app benchmark.

## Decision from the earlier screen

Offer aligned reuse for repeated documents where the user can retain one session. Keep temporary BF16 projections experimental because the fresh-read benefit is modest and peak memory increases. A reduction of 30–50% for a new long document remains an open goal. Before rollout, test more document lengths and domains, particularly where the edited prompt changes the chunk width, and measure first visible text in the packaged app.
