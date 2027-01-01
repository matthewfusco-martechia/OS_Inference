# Syntax check of the disabled 32K source template

**Both syntax checks passed.** The Swift parser and C++ syntax checker each
returned zero with empty diagnostic streams. This verifies the original
disabled template on the current build tools. It leaves the later
observer template, type checking of the Swift worker, linking, tokenization
and answer quality open.

## Why the earlier checks stopped

Running test discovery on the [historical harness](../FitTransferRetry/test_natural.py)
reached a missing `REPO` variable before either compiler. Only the direct
entry point initializes it. That harness also reads earlier result files
when it assembles its sources. We left the harness alone and separately
reconstructed the source map using the original 11 authenticated source
files. Six of the eleven public mirror files matched. We did not mix
the two providers.

The first device registration ran only the Swift command. It returned
zero and left one zero-byte `modules.timestamp` in a directory that
was required to be empty. The inventory check stopped the job before
C++. The wrapper and supervisor exited 1. An offline reviewer returned
zero for reproducing that refusal. The registration remains spent.

A later registration stopped before submission when the system
reported 44 additional swap-ins. The wrapper exited 1. No supervisor
or compiler started on that attempt. The refusal remains in the record.

## New registration

The fixed and disabled maps were reconstructed in memory. Reversing
the 17 edits recovered the original bytes. The source set contained
12 files including the inert build script. We never executed that
script. We preserved all staged file hashes, argument order and flags
from the earlier registration. Each tool received separate temporary
and module directories. The module inventory permitted only a private,
single-link, zero-byte timestamp in a completed role's own directory.

| Check | Exit | Diagnostic bytes | Module artifacts |
| --- | ---: | ---: | --- |
| Swift frontend parse, three files | 0 | 0 | one empty timestamp |
| C++17 syntax, engine translation unit | 0 | 0 | none |

The M5 Pro had 48 GiB and AC power. The passive record ended with
300.039 stable seconds. Four admission checks recorded
94–99% idle CPU and a maximum of 0% GPU use.
All 15 in-trial guards passed with no change in either swap counter.
The wrapper, supervisor and independent review each returned zero.

## Reproduction and remaining decisions

Run `python3 -I -B -S audit.py` and
`python3 -I -B -S -m unittest discover -s .` here with Python 3.11 or later.
The audit reconstructs the source digest and the two commands from the
[redacted manifest](observed.json) and the pinned harness syntax. A
sorted source digest alone cannot detect reordered Swift arguments.
The public replay starts no compiler and requires no private checkout.
The original source provider and full compiler transcripts remain private.

No question, held-out input or checkpoint was used in this experiment.
Keep the [natural observer](../NaturalSource/) disabled. Migration and
fallback, source and dependency identity, seven tokenizations and fresh
forced compilation must be independently verified. Require 21 fixed
positions and a successful seal before any of the 21 natural completions.
The 42 planned observations cover matched variants of seven cases. This
experiment scores zero positions.
