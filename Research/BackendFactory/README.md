# Select a native backend for each open session

**Research only.** This experiment checks whether trusted C++ code can select a backend when a model opens, while existing C clients keep the Metal entry point. The experiment generates a separate copy of the engine for tests. It changes no production source, C declaration, linked application or MLX fallback.

## Decision

**Pass for CPU mocks only. Keep disabled.** On the M5 Pro on AC, all three compiles and all three programs exited successfully. The compiler logs were empty and all three result lines matched exactly. Independent replay verified the inputs, program digests, ordered exits, wrapper and supervisor receipts, and 29 resource checks. CPU idle ranged from 95% to 99% during admission and GPU use was 0% at those readings. System swap counters stayed unchanged.

This is a portable C++ boundary check. It gives no evidence of faster inference, live cache hits, model quality or lower peak memory. Keep the standard reader and existing MLX fallback.

## Contract

The [original engine](../../Sources/OscillaEngine/Engine.cpp) opens a checkpoint and calls `makeMetal` directly. The [overlay](overlay.py) adds one internal C++ entry point, `openWithFactory`, whose factory must have the same function type as `makeMetal`. The existing `osc_open` delegates to this function with the default Metal factory. Linking still requires that symbol.

A successful open calls the factory once. The caller supplies the selection. Each session owns its backend, keeps the checkpoint mapped through backend destruction and retains no factory pointer. The factory must finish using the borrowed kernel source before returning. Null results and C++ standard exceptions take the existing error path. No global route, automatic retry or user-supplied pointer is supported.

The [source checks](test_source.py) verify both modified files against their original digests and reverse the edit byte for byte. Public headers, Metal source and the two existing project tests must also match their pinned inputs. The [recipe checks](test_recipe.py) independently pin all nine files that enter the scratch build.

## Reproduce on macOS

With Xcode command-line tools and Python 3, run from this directory.

```sh
python3 -I -B -S -m unittest discover -s . -v
python3 -I -B -S replay.py
```

The second command compiles three disposable C++17 programs. Each executable uses link-time mocks. The first maps [its test source](FactoryTests.cpp) as a synthetic shard. No checkpoint, tokenizer, network service or Metal framework is required. The script reproduces the compiler arguments and expected program outputs. It does not reproduce the original queue or resource monitor.

| Check | Required behavior |
| --- | --- |
| Per-session factory | Two live handles have different mock predictions. Closing one leaves the other usable. A later standard open selects the default. |
| Failed construction | Reject invalid inputs, checkpoint failure, a missing factory, a null backend and a throwing factory. Destroy temporary backends while mappings are readable. |
| Cancellation and recovery | Cancel at the first token and with work in flight. Drain the pending work on a failed wait, invalidate reuse, then complete the following request. |
| [Prefix tests](../../tests/project/ProjectPrefixTests.cpp) | Keep geometry, streaming, isolation, cancellation, final drain and chat admission checks. |
| [Combined resume](../../tests/project/CombinedResumeTests.cpp) | Preserve original positions and callback order across all 16 synthetic traces. |

The two handles receive interleaved calls from a single thread. This does not qualify concurrent use of one handle, a real Metal backend, memory reclamation by the operating system or automatic hardware selection. Any route change still needs real output and active-state checks, equivalent fallback, measured resource limits and matched whole requests at both lengths.
