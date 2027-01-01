# Isolated Swift typechecks for three reader variants

All three reduced readers passed the Swift typechecker. Each role left
one empty temporary marker and 106 module files. The four snapshots
showed changes only to the role running at that step. No reader was
linked or run.

## Experiment

The [first registration](../ReaderScratch/) stopped when an empty file
remained in a shared temporary directory. That refusal stands. A new
registration used the same seven source files, compiler arguments
after substituting the trial root, 51 module inputs and 33 header inputs.
The three commands ran in order, each with a separate module cache
and a separate temporary directory. We recorded the initial state,
checked both sets of directories before each command, recorded their
state after each command and checked them again after the supervisor
released the queue.

| Reader | Typecheck exit | Diagnostic bytes | Module files | Empty markers |
| --- | ---: | ---: | ---: | ---: |
| Untouched | 0 | 0 | 106 | 1 |
| Sham | 0 | 0 | 106 | 1 |
| Cap | 0 | 0 | 106 | 1 |

Each cache held 67 Clang syntax trees, 38 Swift interface records and
one timestamp. Only the single empty marker defined by the earlier
protocol was permitted in each completed temporary directory. An
unexpected file, a change in an inactive directory, a diagnostic,
a failed exit or a failed resource check would have stopped the job.
Snapshots cannot detect all transient changes between checks.

## Operating conditions

The M5 Pro had 48 GiB and AC power. The passive period initially
recorded 38% GPU use and included four swap-ins. The quiet interval
restarted and lasted 304.978 seconds. At admission, CPU idle was
98–100% and GPU use was 0%. All 20 in-trial guard observations passed
with unchanged swap counters. The supervisor, wrapper and independent
review returned zero.

System wired memory ranged from 215,973 to 224,346 pages of 16 KiB.
The separate model gate requires at most 208,531 pages across the
observation period. This window was ineligible for model work.

## Decision and reproduction

The next step is an isolated link and independent binary review.
Keep model startup, memory savings, prefix reuse, correct completion
and user-visible latency unqualified. The standard reader and fallback
remain unchanged.

Run `python3 -I -B -S audit.py` and
`python3 -I -B -S -m unittest discover -s .` from this directory.
[The public record](observed.json) replaces private directory identifiers
and file seals with ordinal labels that preserve equality. The replay
checks the pattern of changes and the previous refusal. Verifying the
original files requires the private inventories.
