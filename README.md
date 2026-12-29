# OS Inference

## Research checkpoint · 29 December 2026

[Development roadmap and competitive scorecard](Review/docs/prefill/project-cycle2/ROADMAP.md)

**Development integration checkpoint.** This branch combines the guarded session host and isolated projection probes. The research snapshot and separately measured paths are available below. The integrated tree still needs its own hardware acceptance run.

[Performance decisions](docs/performance-research.md) · [Concurrency decisions](docs/concurrency-research.md) · [Retrieval decisions](docs/retrieval-research.md)

**Experimental branches.** Use [main](https://github.com/matthewfusco-martechia/OS_Inference/tree/main) for the stable engine. The [engineering review](Review/docs/prefill/project-cycle2/README.md) covers the measured configurations. [Replay the evidence](Review/README.md) or open the [interactive report](Review/docs/prefill/project-cycle2/index.html) locally.

| Branch | Focus |
| --- | --- |
| [development](https://github.com/matthewfusco-martechia/OS_Inference/tree/development) | Integration checkpoint and release decisions |
| [research/performance](https://github.com/matthewfusco-martechia/OS_Inference/tree/research/performance) | Native Metal projections, attention and first-token measurements |
| [research/concurrency](https://github.com/matthewfusco-martechia/OS_Inference/tree/research/concurrency) | Shared histories, cancellation and foreground chat |
| [research/intelligence](https://github.com/matthewfusco-martechia/OS_Inference/tree/research/intelligence) | Retrieval quality, cache precision and exact prediction checks |

On the M5 Pro with external power, the research reader reduced mean time to first prediction by 20.02% at 8K and 16.89% at 32K. This measures prepared prompts after model loading. Both readers still recovered only 4 of 16 fields on the 32K timing panel. The 60% goal remains open. The separate standard 16K comparison missed its generation and follow-up thresholds.

[Independent patch archive](Alternatives/README.md) · [Open release checks](docs/M1-acceptance.md)

## Engine overview

**Oscilla’s local inference engine for Apple silicon.** Run a conversation on a Mac, stream responses from Swift or the command line, and compare the exact tokens with a pinned MLX reference.

[Quick start](#quick-start) · [Swift API](#swift-api) · [Benchmarks](docs/research.md) · [Contributing](CONTRIBUTING.md)

The main branch targets **Qwen3-14B in MLX 4-bit format**. MLX reads the prompt and predicts the first token. Oscilla’s C++ session and Metal kernels generate the following tokens using the same mapped weights and attention cache. Follow-up turns can reuse a verified prefix. Model inference works offline once the dependencies and weights are on disk.

## Choose a branch

| Branch | What you can run |
| --- | --- |
| [`main`](https://github.com/matthewfusco-martechia/OS_Inference/tree/main) | Dense Qwen3 chat, streaming, cache reuse and comparisons with MLX. Start here. |
| [`codex/qwen-prefill-m4`](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/qwen-prefill-m4/docs/prefill) | Experimental prompt processing for long documents. Includes code, timing records and cache checks. |
| [`codex/inkling-native`](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/inkling-native/Apps/InklingBench) | Text-only OSLO Inkling 2 Mini. A separate harness runs mixed 2-bit and 3-bit experts in a vMLX graph. It needs a staged vMLX checkout. |

The research branches measure different workloads. Their fastest settings are experimental and remain outside the defaults on `main`.

## Project session research

This local review branch adds [isolated project sessions](docs/prefill/project-verification/README.md) to the engine. A separate probe lets two agents read an identical authorized prefix, retain independent histories and yield to a short question. A synthetic restart test checks encrypted, owner-scoped storage. The ordinary CLI still starts with an in-memory conversation. The probe is separate from the public Swift interface.

Use the [safe replay and rollback guide](docs/prefill/project-verification/safety-replay.md) for the registered checkpoint, regeneration after a partial edit, and authorization checks. Restrict trials to synthetic fixtures. A signed application still needs identity, key lifecycle, crash recovery, release timing and end-to-end quality checks. This branch carries the default project reader, with no experimental scheduling or prompt kernel selected on startup.

## Quick start

Use a Metal-capable Apple silicon Mac, macOS 14 or newer, full Xcode with Swift 6.2 or newer and the Metal toolchain, and Python 3. The first build needs network access to resolve Swift dependencies.

```sh
git clone https://github.com/matthewfusco-martechia/OS_Inference.git
cd OS_Inference
```

### Check the native backend first

With Apple’s Command Line Tools installed, this optional check builds the C++ engine and compiles its Metal pipelines at runtime. It works without a checkpoint or a Swift package download.

```sh
lockf -k /private/tmp/oscilla-heavy-inference.lock scripts/check-native.sh
```

If `OSCILLA_MODEL_DIR` is set, the check also opens the checkpoint and verifies its shard mappings. Building the chat command and running the full XCTest suite still require Xcode.

### Build and run chat

Get the [pinned Qwen3-14B-4bit checkpoint](https://huggingface.co/mlx-community/Qwen3-14B-4bit/tree/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4) separately. Keep the tokenizer, configuration, index and shards together. Set `SOURCE_MODEL` to the downloaded directory and `OSCILLA_MODEL_DIR` to a **new sibling directory**. Allow space for a second copy if the headers need alignment.

```sh
export SOURCE_MODEL="$HOME/Models/Qwen3-14B-4bit"
export OSCILLA_MODEL_DIR="$HOME/Models/Qwen3-14B-4bit-aligned"

lockf -k /private/tmp/oscilla-heavy-inference.lock \
  python3 -I scripts/prepare-model.py "$SOURCE_MODEL" "$OSCILLA_MODEL_DIR"
lockf -k /private/tmp/oscilla-heavy-inference.lock scripts/check.sh
lockf -k /private/tmp/oscilla-heavy-inference.lock \
  ./oscilla ask "Why does the Moon have phases?" --max-tokens 128
```

Preparation verifies the payload of each rewritten shard. It can hard-link aligned files, so keep both directories read-only. Run preparation once. With the 14B model set, `scripts/check.sh` builds the Release command and runs reduced checks. It reports skipped 4B checks if the optional reference model is absent.

For a conversation, run `lockf -k /private/tmp/oscilla-heavy-inference.lock ./oscilla chat`. Enter one turn per line and type `/quit` to finish. History lasts for the life of the session. Generation is greedy and defaults to 512 output tokens. Input and output must fit the configured context.

## Swift API

Add the local [BaselineBench package](Apps/BaselineBench/Package.swift) to an Apple project and select its `OscillaSessionKit` product. The CLI uses this same [session wrapper](Apps/BaselineBench/Sources/OscillaSessionKit/Oscilla.swift).

```swift
import Foundation
import OscillaSessionKit

func explain(modelDirectory: URL) async throws {
    let session = try await Oscilla(directory: modelDirectory)
    try session.ask("What is a key/value cache?", maxTokens: 128) { text in
        print(text, terminator: "")
    }
    try session.ask("When can I reuse it?", maxTokens: 96) { text in
        print(text, terminator: "")
    }
}
```

Use one serial caller per session. Create a new instance for an independent conversation. The default key/value cache uses BF16. The optional `--kv-bits 4` flag compresses the cache and can change predictions. The model weights stay fixed.

## What we measure

| Workload | Reference | Experimental result | Evidence |
| --- | ---: | ---: | --- |
| Qwen3-14B, first token at 8,192 input tokens on M4 | 71.77 s | 51.04 s | [Four documents, previous build averaged 50.62 s](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/qwen-prefill-m4/docs/prefill/attention2) |
| Qwen3-14B, first token at 32,704 input tokens on M4 | 382.07 s | 276.87 s | [Four documents, previous build averaged 292.84 s](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/qwen-prefill-m4/docs/prefill/attention2) |
| OSLO Inkling, pooled decode on M4 | 34.12 tok/s | 38.59 tok/s | [Compact profile](https://github.com/matthewfusco-martechia/OS_Inference/tree/codex/inkling-native/docs/m4) |

The Qwen comparison uses the original Oscilla engine as the reference. The runs matched the original predictions, including its mistakes. Only **two of eight** answers met the exact task requirements. Peak memory increased relative to the original engine. Inkling compares two execution paths for the **same compressed checkpoint**. See [how to read the results](docs/research.md) for measurements and limitations.

## Explore the engine

- [C++ session and backend interface](Sources/OscillaEngine) and [Metal implementation](Sources/OscillaEngine/Metal)
- [Prompt reader](Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift) and [command-line parser](Apps/BaselineBench/Sources/oscilla/Command.swift)
- [Mac validation, memory accounting and long-context profiles](docs/mac-benchmarks.md)
- [Test fixtures and unit suites](tests) and [milestone criteria](docs/M1-acceptance.md)

This is a research repository. It contains the engine, test inputs and measurements. Supply your own model weights and follow the terms of each checkpoint and dependency.
