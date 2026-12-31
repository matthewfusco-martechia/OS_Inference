# OS Inference development priorities

Prove complete requests on M5 Pro first. Repeat the same suite across Mac tiers with independently frozen controls for each device. Qualify iPhone and iPad separately for memory, sustained performance, energy and interruption. Defer NVIDIA, AMD and Intel implementations until those results justify expansion. Multi-GPU execution follows single-device correctness and accounting.

| Engineering effort | Next decision |
| --- | --- |
| 30% native Metal matrix computation and attention | Diagnose the [first full-width arithmetic failure](../Research/RelayOutcome/README.md). Require exact intermediates and casts before testing a new candidate alongside attention. |
| 20% automatic prefix caching and persistent context | Compare unchanged, edited and unauthorized requests against recomputation. Measure restoration and eviction costs. |
| 20% intelligence preservation | Qualify the 21 forced comparisons before 21 natural completions. Keep prior correct answers and reserved inputs protected. |
| 15% memory efficiency and concurrency | Measure private isolation, cancellation, background completion and p95 chat latency against matched idle. |
| 10% portable core and backend abstraction | Separate backend construction from model loading while keeping one cache and scheduling contract. |
| 5% benchmarking and instrumentation | Require complete startup memory observations and record exact resource refusals. |

These percentages allocate engineering time. They do not predict gains.

See the [phased validation plan](validation-phases.md) for the current decisions, evidence and advance criteria.

## Decision criteria

Measure fresh Qwen3-14B 4-bit time to first token against the original AC-02 mean at each of 8,192 and 32,704 input tokens. Use full precision and zero reuse. Require both lengths to reach 30% lower latency for the intermediate checkpoint and 60% for the stretch goal. Keep prefix hits separate. The [relay analysis](../Research/LayerRelay/README.md) models a schedule. It supplies no measured gain.

Record whole-request latency, time to a correct answer, failures, timeouts, peak memory, cache reservations, generation throughput and energy when available. Divide correct natural completions by total elapsed minutes including failed attempts. Compare against the strongest eligible matched MLX or llama.cpp result under identical hardware, workloads, deadlines and memory budgets. Disclose exclusions and configuration differences. A 25% lead in correct tasks per minute is an aspiration. Leave rankings open when coverage differs.

For equivalent paths compare all predictions and active cache state. For precision changes independently score complete answers with original rules. Preserve the standard reader and MLX fallback. Require verified admission, no swap and peak process memory below 12 GiB on the current M5 study. Retain failures and stopped attempts.

## Backend boundary

[Engine.cpp](../Sources/OscillaEngine/Engine.cpp) directly constructs the Metal implementation with makeMetal. [Backend.hpp](../Sources/OscillaEngine/Backend.hpp) already separates begin, submit, wait and finish. In the next construction change, inject a factory at the platform entry point. Keep kernel source and platform allocation there. Preserve the C interface, checkpoint lifetime, ordered feedback and draining on cancellation. Keep model interpretation, cache authorization, request scheduling and scoring shared. Test the seam with a fake backend and verify unchanged Metal output before enabling it. No additional runtime backend is enabled by this roadmap.
