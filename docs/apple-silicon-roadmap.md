# OS Inference development priorities

Prove complete requests on M5 Pro first. Repeat the same suite across Mac tiers with independently frozen controls for each device. Qualify iPhone and iPad separately for memory, sustained performance, energy and interruption. Defer NVIDIA, AMD and Intel implementations until those results justify expansion. Multi-GPU execution follows single-device correctness and accounting.

| Engineering effort | Next decision |
| --- | --- |
| 30% native Metal matrix computation and attention | The [two exact grid controls](../Research/OperandTarget/README.md) and [signed reduction](../Research/OrderControl/README.md) passed. The [seven role controls](../Research/ProjectionControl/README.md) matched at the registered scope. The [independent activation comparison](../Research/ActivationControl/README.md) rejected the shared activation. The [explicit BF16 correction](../Research/ActivationCast/README.md) passed the isolated frozen product and CPU checks. The [corrected down input and outputs](../Research/CorrectedDown/README.md) passed. [Both attention arithmetic tests](../Research/AttentionFragments/README.md) failed. Check cooperative tensor coordinates, then the causal product and active state. Measure two-layer service in both orders only after qualification. |
| 20% automatic prefix caching and persistent context | Resolve [withdrawal during a read](../Research/ReadRevocation/README.md) before live sharing. Verify unchanged B with a 6,144-token source and a private chat. Charge donor setup and compare both orders against recomputation. Then measure edits, scope changes, restoration and eviction. |
| 20% intelligence preservation | Reproduce the [first wrong digit](../Research/ElmRepeatability/README.md) with the relevant active state. Independently verify the [end-of-answer cursor](../Research/NaturalEnd/README.md). Require 32/32 transferred fields and six complete answers with no loss at both the forced and natural stages. |
| 15% memory efficiency and concurrency | Keep verified peaks below 12 GiB. Measure isolated chat, background completion within 10% of sharing alone, cancellation and p95 chat latency against matched idle. |
| 10% portable core and backend abstraction | Separate backend construction from model loading while keeping one cache and scheduling contract. |
| 5% benchmarking and instrumentation | Account for every refusal, startup and final memory sample and process exit. Include unsuccessful and retried work in correct tasks per minute. |

These percentages allocate engineering time. They do not predict gains.

See the [phased validation plan](validation-phases.md) for the current decisions, evidence and advance criteria.

## Decision criteria

Measure fresh Qwen3-14B 4-bit time to first token against the original AC-02 mean at each of 8,192 and 32,704 input tokens. Use full precision and zero reuse. Require both lengths to reach 30% lower latency for the intermediate checkpoint and 60% for the stretch goal. Keep prefix hits separate. The [relay analysis](../Research/LayerRelay/README.md) models a schedule. It supplies no measured gain.

Record whole-request latency, time to a correct answer, failures, timeouts, peak memory, cache reservations, generation throughput and energy when available. Divide correct natural completions by total elapsed minutes including failed attempts. Compare against the strongest eligible matched MLX or llama.cpp result under identical hardware, workloads, deadlines and memory budgets. Disclose exclusions and configuration differences. A 25% lead in correct tasks per minute is an aspiration. Leave rankings open when coverage differs.

For equivalent paths compare all predictions and active cache state. For precision changes independently score complete answers with original rules. Preserve the standard reader and MLX fallback. Require verified admission, no swap and peak process memory below 12 GiB on the current M5 study. Retain failures and stopped attempts.

## Development sequence

Pursue the first two items together on M5 Pro. Each later item depends on measured correctness and explicit resource limits. The sequence sets priorities and implies no current capability.

1. Select the fastest verified path for each device, model and workload. Fall back on missing evidence or device mismatch.
2. Fit larger models into smaller budgets with accountable weights, temporary storage and cache reservations. Compare measured peak and sustained use.
3. Restore unchanged project context only with opt-in, authorized scope and matching identities. Recompute after invalidation.
4. Batch active requests while protecting chat tail latency and background progress. Measure both under sustained load.
5. Predict reusable prompt work only for authorized context. Count discarded work, memory costs and energy.
6. Enable speculative decoding only after output verification and a measured reduction in time to a correct answer.
7. Compare sustained throughput, thermal behavior, battery impact and energy per generated token.
8. Extend model coverage through the portable core. Prove each architecture on Mac, then qualify mobile separately.
9. Tune per-device settings with controlled benchmarks and invalidate saved choices after a relevant version change.
10. Package a developer SDK once the supported interface, test matrix, failure behavior and resource guarantees are stable.

## Backend boundary

[Engine.cpp](../Sources/OscillaEngine/Engine.cpp) directly constructs the Metal implementation with makeMetal. [Backend.hpp](../Sources/OscillaEngine/Backend.hpp) already separates begin, submit, wait and finish. In the next construction change, inject a factory at the platform entry point. Keep kernel source and platform allocation there. Preserve the C interface, checkpoint lifetime, ordered feedback and draining on cancellation. Keep model interpretation, cache authorization, request scheduling and scoring shared. Test the seam with a fake backend and verify unchanged Metal output before enabling it. No additional runtime backend is enabled by this roadmap.
