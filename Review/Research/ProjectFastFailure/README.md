# Fast-K32 attempt 07

Run from the repository root. Both commands use the standard library and pinned source. The only observed inputs are the sealed fast-k32-01 package.

```sh
python3 -I -B -S Research/ProjectFastFailure/diagnose.py
python3 -I -B -S Research/ProjectFastFailure/test_diagnose.py
```

The series stopped during the reference audit of the archival dictionary request. Its paired native process at 06 passed. Seven retained rows match 448 registered IDs. Three pairs have matching active planes. Zero timing pairs ran. There is no retained 07 result, clock, plane list, sample or exception message, so its answer and cache equality are unknown.

## What the phase establishes

- In [launch.py](../ProjectFastK32Check/launch.py), successful exit, identity checks, power and swap checks, the route, logical KV receipt, basic stdout checks and initial redaction all precede return from capture. The runner then checks the build again. The registered control flow places all of these before the reported failure.
- In [fast.py](../ProjectFastK32Check/fast.py), the `verify` phase surrounds `Study.observation`. A normal ID or score mismatch, foreign marker or sampled peak at the limit returns a flag. The cross-arm cache comparison happens only after writing the full observation. Those ordinary failure flags and pair comparison cannot by themselves explain this receipt. Their absence also cannot establish a pass.
- [G32 validation](../ProjectG32Check/g32.py) and the [process checks](../../scripts/project/report.py) can raise on output reconstruction, timing, poll coverage and accounting. Scoring exceptions or another runtime exception could also produce the same four-field receipt. A normal child exit does not clear those checks.

## Sensitivity and next observation

Maximum poll intervals at 05 and 06 were 1.333873 s and 1.450516 s against a 1.5 s ceiling. All previous maxima were under 0.975 s. On 06 the latter interval ran from 41.742512 to 43.193028 seconds. [The sampler](../../scripts/project/campaign.py) timestamps after footprint collection. Scheduling, power and swap queries and footprint collection can all affect the interval. No component times survive.

The tests use the original observation function in memory with a constant dummy prompt and toy decoder. Reusing the 06 sampling pattern on either synthetic route works. Delaying one sample by 49 ms still works. Adding 50 ms instead crosses the coverage limit and raises. Other synthetic exceptions reach the same phase. This demonstrates how distinct errors collapse into the same recorded phase. It cannot identify the failed guard in 07 or justify changing the limit.

A further observation is useful only to localize a recurrence or obtain new dictionary parity evidence. Register a separate single native then reference audit pair for the same `archive_dictionary` prompt, original binary and stage, fixed route flags and 64 IDs, bound to the failed package. Stop on the first violation. Keep the original polling, power, memory and all other limits. Before final validation, retain only sanitized numeric evidence, digests, IDs, logical plane receipts, poll timestamps and a fixed reason code for the first rejected check. Separate the raw stdout round-trip, clock, coverage, memory, scoring, anchor and paired-state checks. Avoid logging prompts, decoded text, paths, stderr or exception strings. A clean pair cannot reconstruct 07, finish the original study or authorize timings. No device observer is launched or scheduled here.
