# OS Inference · Persistent goal

Deliver a release candidate on the M5 Pro that lets one user and two agents work on the same project with one loaded Qwen3-14B model. A user can ask a question while the agents work, cancel either agent without affecting the other, quit, edit a file and reopen the project with permission. Keep new-document latency, repeat visits and interactive chat as three independent results.

**Next review.** Combine the two-slot reader and one-layer chat interruption as separately switchable experiments. Compare each change alone and then together, using both a shared and an unrelated project. Keep disk restore opt-in and experimental. The eight-agent study is a separate research build. [First 72 hours](PLAN.md#the-next-72-hours-of-engineering)

## Run three workstreams in parallel

| Owner | Next deliverable | Decision |
| --- | --- | --- |
| Performance | Profile the largest remaining matrix operation at 8,192 and 32,704 tokens. Predict an end-to-end saving, then test one independent change on unseen documents. | Target 30%, then 60% less time to the first token at both lengths with zero reuse. Require repeat wins, matching predictions and matching active state. |
| Memory and scheduling | Admit only authorized, compatible histories. Compare one live session, two private branches, restart after an edit and chat during both reading and generation. | Defer work that cannot fit. Reject stale data, shared private state, unbounded waits and regressions in successful tasks. |
| Independent verification | Replay the exact package. Separate engine differences from reference errors. Test beginning, middle and end retrieval, formatting, multi-turn tasks, code and tools on unseen cases. | Block a change at the first unexplained divergence or new task failure. Reproduce the fallback and document unresolved reference failures. |

The coordinator owns the control builds, priorities and integration branch in OS_Inference. Use one exclusive benchmark queue per physical device. Coordinate the M5 Pro with Optimizations and wait for the Mac app team’s lock. Only use the M4 within an authorized rental with verified automatic release. Never substitute one machine’s timings for the other’s. Leave app UI work with Claude Code.

## Make each change earn its place

1. **New project.** Compare identical power, weights, prompt IDs, cache, output limits and arithmetic. The battery targets are 3.62 s at 8K and 19.54 s at 32K. An AC run needs its own control. Keep single-session sampled peak below 12 GiB with no swap-outs.
2. **Returning project.** Restore only encrypted, opt-in state for the same owner and authorized public tokens. Charge startup, validation and I/O. Test edits, revocation, deletion, interrupted writes and corruption. Recompute from the first unsafe boundary. A revoked request stops.
3. **Busy project.** Preserve chat responsiveness while agents advance. Compare loaded and idle p95 on at least 100 matched arrivals per condition, targeting no more than 10% extra wait. Count correct tasks per minute, skipped work, cancellations and peak memory. Test 1, 2, 4 and 8 agents before considering 16.
4. **Release.** Pass the [Mac acceptance checks](../../M1-acceptance.md). Verify the signed application, visible response, isolation and rollback. Enable only the tested combinations. Keep the original reader and MLX fallback. Evaluate OSLO Inkling separately after the dense path qualifies.

## Resume the next cycle

Read the [latest decision](README.md), [measurements](MEASUREMENTS.md) and [plan](PLAN.md). Verify the [evidence](REPLAY.md) and reproduce the matching control. Register each hypothesis, owner, build, fixture and rejection rule before timing. After two unsuccessful rounds on the same idea, pause it and choose the next measured bottleneck.

At handoff, record **integrate, revise, retire or pending** for each change. Include the user-visible benefit, task and parity results, memory, device time, cloud cost, remaining lease, first failure, evidence path and next action. Keep failed and incomplete runs visible.
