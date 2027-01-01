# Known-answer test for the Swift end frame

**Both synthetic vectors compiled and passed on the M5 Pro. The natural answer collector stays disabled.** The first vector exercises message and newline framing. The second checks nonzero multibyte words in little-endian order. Each frame contains 1,376 bytes. Both expected digests appear in the pinned [Swift fixture](../NaturalSource/FrameFixture.swift), and Python independently recomputes them.

## Scope

The [source study](../NaturalSource/README.md) established reversible editing and the expected source digests. Could the result still parse, and would the standalone Swift code reproduce both known answers? Require both syntax checks on each map, followed by a successful build and clean exit of the fixture. Any error, guard stop, wrong registration or incomplete evidence excludes the attempt.

The first generic discovery command for an earlier test stopped with undefined `REPO`. Its source test expects a separate Git checkout argument and was never counted as a compiler result. This study instead verified the complete 12-file source maps against both registered digests, then staged nine source and header files per map. Both included the unconditional execution refusal. The modified template also contained the transport refusal.

| Step | Outcome |
| --- | --- |
| Original and modified Swift command, reader and session | Both parse checks succeeded |
| Original and modified C++ engine | Both syntax checks succeeded |
| Standalone Foundation and CryptoKit program | Compiled, then exited 0 with both self-checks enabled |
| Output transport, collector and model | No execution |

All six commands returned zero and wrote empty logs. The four admission pairs on AC recorded 98–100% CPU idle and 0% GPU. All 29 guard records passed, with unchanged system swap counters. Wrapper, supervisor and independent review exited successfully. [Recorded intervals](observed.json) include supervision and belong to this one test. They provide no inference performance estimate.

## Reproduce

In this directory run `python3 -I -B -S audit.py` and `python3 -I -B -S -m unittest discover -s .` to check the public aggregate and vectors. These commands do not compile code. To run the standalone program on macOS, use an empty temporary directory as `OUT` in an eligible test window.

```sh
swiftc -parse-as-library -Onone -j1 ../NaturalSource/FrameFixture.swift -o "$OUT/frame-fixture"
"$OUT/frame-fixture"
```

Recreating the syntax checks requires the separately authenticated complete maps. The checks do not type-check or link the Swift engine. Neither vector is an actual model answer. Independent evidence retention, frame delivery and acknowledgement before output release still require separate qualification. Preserve all earlier holds and require 21 verified fixed-length positions before the 21 natural completions.
