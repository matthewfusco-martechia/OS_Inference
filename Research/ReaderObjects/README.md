# Rebuilding the native components of the prefix reader

Two fresh builds matched the six previously verified object files on
an AC-powered M5 Pro with 48 GiB of memory. The object stage passed.
We have yet to link or run the reader.

## Question and method

The [Swift typechecks](../ReaderTypecheck/) established that three reduced
readers could be checked in isolation. Before linking them, we tested
whether the native dependencies could be reproduced from the registered
25-file source set. We held the ARM64 target, optimization level and
source order fixed. The new build used an absolute compiler path and an
explicit macOS SDK root. The old command used path resolution and an
implicit SDK. The byte comparisons establish output equality on this
machine. They cannot establish which SDK the original driver selected.

Each command had to exit cleanly with an empty log and produce one
separate nonexecutable object. Both batches had to match the registered
SHA-256 values. The private reviewer reopened all 12 files, checked
their headers, inventory changes and digests, then replayed the
supervisor and compiler receipts.

| Source | Bytes in each build | Matches to original |
| --- | ---: | ---: |
| Engine.cpp | 20,976 | 2 of 2 |
| ProjectBudget.cpp | 1,080 | 2 of 2 |
| ProjectPrefix.cpp | 20,000 | 2 of 2 |
| Checkpoint.mm | 38,256 | 2 of 2 |
| MetalBackend.mm | 76,144 | 2 of 2 |
| ArchiveIO.cpp | 7,688 | 2 of 2 |
| **Total** | **164,144** | **12 of 12** |

The guarded stage closed in 18.8074 seconds against a strict 60-second
ceiling. This interval covers the serial builds and in-stage checks.
It excludes queue admission and independent replay. The supervisor,
wrapper and independent reviewer returned zero. A separate script
assembling the summary initially failed to parse. It executed no
statements. We corrected that script and replayed the existing
receipts without recompiling.

## Limits and next decision

An initial GPU reading of 96% restarted the quiet period. The final
quiet interval lasted 300.044 seconds. Admission CPU idle was 91–99%
and GPU use was 0–1%. All 54 guard observations passed with unchanged
swap counters. The passive window recorded 214,712–232,903 wired
pages of 16 KiB, above the separate model prerequisite of 208,531.
We have no measurements of prefix reuse, model memory or answer speed
from this step. The next test is a separate link of the untouched,
sham and capped readers with independent binary inspection before use.

## Public replay

Run `python3 -I -B -S audit.py` and
`python3 -I -B -S -m unittest discover -s .` here.
[The summary](observed.json) gives each source, batch, compiler exit,
diagnostic bytes, object bytes, guard count during the command, start
and end in nanoseconds from the shared timer, equality to batch one
and equality to the original. It preserves aggregate health and outcome
checks. Verifying the underlying hashes requires the private objects
and receipts. The public replay grants no permission to launch a model.
