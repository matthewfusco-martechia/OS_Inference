# Reviewing the seen K32-02 recovery screen

This CPU-only addendum uses the original catalog replay as its input. It reads no
prompt files, generates no new cases, and cannot authorize a run. It applies the
linked checks in [RETRIEVAL.md](../ProjectOutcomes/RETRIEVAL.md) when integrated
with ProjectOutcomes. The original 8K comparison already blocks confirmation.

## Reproduce

The synthetic tests need Python 3.10 or later and its standard library. Run from
the repository root. To add the archived check, point `--k32` only at the completed
seen screen, with `verified.json`, `data/plan.json` and `data/00.trace.json` through
`data/17.trace.json`. In the isolated checkout, prefix the evidence path with
`../project-cycle2/`.

```sh
python3 -I -B -S Research/ProjectRecoveryReview/test_review.py
python3 -I -B -S Research/ProjectRecoveryReview/test_review.py --k32 docs/prefill/project-cycle2/evidence/k32-02
```

For integration, use the catalog's complete, trusted bank after replay. Each
entry holds its type, summary and full report. Pass the parsed plan and ordered
traces from the same verified package to calculate the optional external
intervals. Keep this addition in memory, preserving the signed-off summary.

```python
import json
import runpy

R = runpy.run_path("Research/ProjectRecoveryReview/review.py")
kind, summary, verified = bank["k32-02"]
timing = R["intervals"](plan, traces)
bank = dict(bank)
bank["k32-02"] = kind, dict(summary, recovery_intervals=timing), verified
review = R["review"](bank)
print(json.dumps(review, sort_keys=True, allow_nan=False))
```

The source pins the plan, evidence, primary report and ordered trace list. It
uses sorted compact UTF-8 JSON with a final newline. A missing interval input
yields null gaps. A changed interval or primary report fails validation.
The checker relies on the prior catalog replay for the original decoded strings,
ID hashes, build provenance, order, swap and sample validation. The test against
the archived report alone does not repeat those primary checks.

## Reading the measures

The 32K set has eight requests and 48 requested fields. Some share source
material. Treat neither the slots nor the forced predictions as independent
documents. The station order is reconstructed from the earlier wording seeds.
All three views use only the response before the first recognized stop.

| 32K view | G64 | K32 |
|---|---:|---:|
| Frozen position after extracting standalone six-digit runs | 28 | 47 |
| Position among all digit runs, counting malformed runs as slots | 37 | 47 |
| Requested codes appearing in any slot, counted once per request | 40 | 47 |
| Strictly correct responses out of eight | 4 | 7 |

A malformed run can shift the frozen alignment. The two extra views offer no
additional credit. K32 missed the eighth requested code in the archived logbook,
Elm, after seven correct replies. ID 49 was the first stop. Stop ordinals are
one-based. First changed ID indices are zero-based across all 64 predictions.
At 8K both profiles gave the correct answer and stopped on ID 28, yet 32 forced
IDs differed after the stop.

Time deltas are candidate minus control. Percentages compare arithmetic means.
The forced duration is the first ID plus 63 decode intervals. It does not
measure natural stopping time. The 32K means fell 3.38% and 3.40% for first ID
and forced completion. Only three of eight pairs improved on either measure.
The median pair differences were +106 ms and +37 ms. Omitting the chat request
left a 0.56% reduction in mean time to first ID. Each timing summary includes
all single-request omissions and the split by first arm. Gaps run from estimated
first-process exit to second-process spawn, outside the model timers. Seven of
eight long gaps exceeded 60 seconds. The median was 446.42 seconds. The 18
traces recorded 1,118 poll attempts including two final exit misses.

## Decision boundary

The lone 8K pair took 10.71% longer to first ID and 8.84% longer to forced
completion. Pooled timing or later runs cannot erase those regressions.
`decision.checks` keeps the initial order, reverse repeat, fresh K32 cache
audits and crossed diagnostic separate. Missing, conflicting, partial or
unlinked prerequisites prevent a positive result. The diagnostic must preserve
the independent controls, match the four crossed cells per document, improve
strict correctness without losing fields or checks, and meet both mean timing
targets. The two fresh cache checks per length only support repeatability on
those baseline prompts.

`confirmation_ready` is an offline screening result. An existing confirmation
entry also blocks it. This review cannot establish that a study outside the
submitted catalog was never opened. `release_qualified` is always false. There
is no launch path and no inference about general quality, reuse or cache
interoperability.
