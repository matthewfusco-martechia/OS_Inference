# OS Inference development roadmap

Approved for staged development on 29 December 2026. These priorities guide research. Only the [measured results](README.md) and [release checks](../../M1-acceptance.md) establish what a specific build can do.

**The product goal is one local model that can read a new project, keep authorized work across visits and serve a user while two agents make progress.** Start with Qwen3-14B on Apple silicon. Keep the portable C++ core, Metal backend, Swift interface and verified fallback. The Oscilla app team owns the macOS UI.

## The next cycle

Develop hardware selection and memory admission together. A faster path is useful only if the complete request fits, reproduces the verified result and leaves the promised capacity available for chat. Keep three tracks active in parallel. Use the same frozen prompts and comparison rules through each experiment.

| Track | Next measurable result | Decision rule |
| --- | --- | --- |
| Performance | Record the selected and executed path, fallback reason, memory requirement and time to first ID on fresh 8,192 and 32,704 token prompts. Test both orders on the same hardware. | Zero history reuse. Beat each matched control consistently, then test unseen inputs when eligible. Require exact greedy IDs and active state for equivalent paths. The first checkpoint is 30% lower wait. The goal is **60% lower wait at each length**. |
| Memory and concurrency | Exercise a shared and an unrelated project, a constrained memory budget, a cancelled chat before transfer and after delivery starts, and independent background progress. | Reject private crossover and stale grants. Keep sampled peak below 12 GiB with zero swap-outs. For each length and stage measure 100 matched loaded and idle arrivals. Both planned-arrival and actual-submission p95 ratios must be at most 1.10. Include late and deferred arrivals. |
| Intelligence | Reproduce each 32K missed field, compare the same records in different request orders and evaluate strict replies under identical conditions. | Preserve every original miss. Separate free responses, user-requested structured output and evaluator-supplied histories. Stop a candidate on a lost field, stop, format, exact answer or unexplained state change. Follow the [retrieval rules](../../../Research/ProjectOutcomes/RETRIEVAL.md) before any new confirmation. |

The [M5 Pro AC comparison](evidence/ac-02/verified.json) sets the fresh-read baseline. The original mean was 10.320 s at 8K and 54.256 s at 32K. The current means were 8.255 s and 45.091 s, reductions of 20.02% and 16.89%. Reaching 60% requires at most 4.128 s and 21.702 s respectively, rounded for display. Use unrounded values in decisions. Both paths scored 15/16 fields at 8K and 4/16 at 32K. Agreement still permits a wrong answer. Keep [battery and M4 controls](../../../Research/ProjectSelection/README.md) separate.

## Priorities in order

| Priority | What to build | Evidence required before adoption |
| --- | --- | --- |
| 1. Hardware-adaptive execution | Select the quickest verified implementation for the exact device, model, software, power state and workload. | Prove dispatch identity and fallback on unsupported builds, missing evidence, changed cache geometry and pressure. Preserve the original engine and MLX route. |
| 2. Intelligent memory management | Account for weights, retained and paused state, transient work, replacement overlap and a foreground reserve before allocating. | Sweep fixed budgets, including exact limits and one byte below. Defer an over-budget job without changing live state. Demonstrate a larger usable model at the same measured budget before claiming capacity gains. |
| 3. Persistent project memory | Restore verified unchanged public context only after explicit opt-in. Bind protected state to its owner, project, grant, model and compute settings. | Charge startup, authorization, validation and I/O. Test edits, interrupted writes, corruption, revocation and deletion. On a miss, recompute from the last safe boundary. Stop on revoked access. |
| 4. Continuous batching | Admit compatible work at bounded interruption points. Preserve private histories, chat priority and background progress. | Compare serial, single-live, shared and batched execution at 1, 2, 4 and 8 sessions. Report waits, starvation, cancellation, retained memory and correct tasks per minute. Test 16 only after the smaller cases qualify. |
| 5. Predictive prompt caching | Prepare only authorized reusable public context while resources allow. Recheck grants and identity before use. | Compare with demand-only caching. Count useful hits, wasted work, extra bytes, energy, user-visible delay and invalidation after edits. Never charge a predicted hit as a fresh read. |
| 6. Adaptive speculative decoding | Use a draft path only when verification protects the target answer, including rejected spans and rollback. | Match normal generation under the agreed policy. Include draft setup, rejected work, memory and energy in time to a correct answer. Disable on drift or a measured slowdown. |
| 7. Energy and sustained speed | Adapt work to battery and thermal conditions. | Compare stable AC and battery blocks separately, including sustained load, energy per generated token and throttling. Record missing counters explicitly. |
| 8. Architecture compatibility | Extend one runtime contract to additional backends and model families. | Verify tokenizer, position handling, cache format, output and fallback for each architecture. Test OSLO Inkling independently after dense Qwen qualifies. Score vision separately. |
| 9. Automatic tuning | Choose settings from reproducible, controlled trials and maintain a versioned device profile. | Verify on unseen inputs before adoption. Invalidate settings on build, driver, model or workload changes. Preserve rollback and avoid exploratory tuning during a user request. |
| 10. Developer SDK | Expose model loading, streaming, cancellation, history permissions, memory limits and metrics through a stable interface. | Run a second client against the same checks, including typed errors, version compatibility and fallback. |

## Competitive scorecard

Compare OS Inference, MLX and llama.cpp on the same machine and workload when eligible. Freeze prompts, token counts and stop conditions, tokenizer and template, checkpoint, quantization, cache precision, position settings, build, clocks, concurrency, order, power and memory budget. Record geometry and role separately for each run. If a checkpoint format or backend differs, name the difference and keep a separate row. Do not rank unmatched configurations. An unavailable or invalid observation is missing evidence.

| Metric | What counts |
| --- | --- |
| First-token wait | Time from prepared input to first predicted ID on a loaded model. Also report submission to first visible text, cold load and tokenization separately. Compute the reduction as 1 − candidate mean / original mean at each length. |
| Correct completed answer | Use the actual natural stop or terminal callback clock and a strict task scorer. Show completed, incorrect, truncated, cancelled, timed out, deferred and unmeasured counts. A missing clock cannot be reconstructed by prorating a generation average. |
| Generation speed | Tokens after the first prediction divided by the measured generation interval. Keep forced output, usable text and natural stops distinct. |
| Peak memory | Report process samples, lifetime high-water marks, physical footprint, allocator and logical cache counts separately. Include swap-outs and sampling gaps. |
| Correct tasks per minute | Count strict successes divided by total elapsed minutes under each fixed budget. Include time spent on failed work, idle periods within the service window and retries. Count a completed task once. Show service and full-process time separately. |
| Concurrency | Compare busy and idle p50 and p95 from matched arrivals. Separate queue, pickup and service time. Report each background task’s completion, interruptions and cancellations. |
| Energy per generated token | Record measurement scope and duration, idle control, tokens and total joules. Keep prompt, decode, speculative work and discarded caching overhead visible. Report unsupported hardware counters as unavailable. |
| Long-context accuracy | Keep exact replies, requested fields, positions, ordering, visibility, stop behavior, privacy violations, token equality and active-state agreement as separate measures. Count independent documents as well as repeated requests. |

The [aligned MLX comparison](aligned/verified.json) uses different cache settings from the research reader. Do not substitute it for the 8K or 32K baseline. A matched three-engine comparison and energy measurements remain open. Reserve unseen evaluation inputs for a fixed candidate that passes the earlier gates.

## Handoff

Follow the [milestone workflow](HANDOFF.md). Preserve active tests and one heavy queue per physical device. Keep experiments off by default, publish negative results and stop at unexplained divergence. A research decision does not change the signed app. Recheck the fallback and the integrated tree before any release claim.
