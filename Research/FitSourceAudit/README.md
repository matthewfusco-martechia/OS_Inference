# Source readiness for the 32K fitted-cache comparison

**The original source set and Release dependencies are available. Physical qualification remains open.** A check against the published Review directory found six matching files out of eleven. The original offline Git store supplied all eleven required files from a single frozen revision. The source-only reconstruction reproduced the registered twelve-file output and stage digests.

## What the check establishes

| Check | Observed | Decision |
| --- | --- | --- |
| Published Review tree | 6 exact, 4 different, 1 missing | Exclude as a complete source provider |
| Original Git source | 11 of 11 exact | Accept for offline reconstruction |
| Generated source | 12 of 12 match the frozen output map | Keep the registered source |
| Project Release kit | 77 verified files, including 20 linked objects | Accept this inventory for the 32K role |
| Tokenizer package | 26 matching files | Accept package bytes only |
| Forced comparisons and natural answers | 0 and 0 in this check | No model or accuracy result |

The public snapshot lacks `Command.swift`. Its `Backend.hpp`, `Engine.cpp`, `MetalBackend.mm` and `OscillaEngine.h` differ from the required revision. Combining files from different revisions would invalidate the comparison. The [source-only audit](audit.py) calls the existing [frozen reconstruction](../FitTransferRetry/verify.py) using the original Git objects with replacements and lazy fetching disabled. It verifies individual files and aggregate identities. The tokenizer package is read as bytes, without loading it. [Observed digests](observed.json) contain no weights, input text or answers.

The [previous preflight](../FitTransferRetry/preflight.json) records a broader historical verification. This new check answers a narrower question about current file availability before opening model or evaluation inputs. It cannot establish a current model, executable, tokenizer runtime, authenticated parent replay, independent supervisor outcome or authorized run.

## Reproduce

From this directory run `python3 -I -B -S test_audit.py` for seven offline tests. A full source comparison also requires the registered original Git repository, the project-release Xcode directory and the approved tokenizers package directory. Use physical paths in an isolated environment. No model or device argument is accepted.

```sh
python3 -I -B -S audit.py "$SOURCE" "$KIT" "$PACKAGE_DIR" | diff -u observed.json -
```

Before collection, require a separately qualified stock reader and fallback, authenticate current inputs and toolchain, then bind the actual collector and build in a new registration. Retain all earlier refused, interrupted and wrong results. Require all 21 forced comparisons before the 21 natural completions. Those 42 observations cover seven cases across three variants and two modes. They provide six scored transfers plus a prerequisite control. Keep the target of 32 correct fields, six complete answers and no lost correct answers. The separate wrong-digit case and reserved inputs stay outside this check.
