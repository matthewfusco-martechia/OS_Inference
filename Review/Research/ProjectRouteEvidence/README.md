# AC-02 route observations

[Evidence.h](Evidence.h) contains two immutable C++17 rows in
`osc::evidence::profiles`. They describe a **research comparison** of
the original reader with two length-specific alternatives on two seen
synthetic documents. They grant no authority to enable a product route.
There is no unseen, package, driver, workspace-memory or fallback
qualification in this fixture.

## Verify or regenerate

Use standard Python 3.10+ from the repository root. Only the last command
rewrites the adjacent header. No compiler, tokenizer or checkpoint is
needed.

~~~sh
R=Research/ProjectRouteEvidence
python3 -I -B -S "$R/test_generate.py"
python3 -I -B -S "$R/generate.py" --check
python3 -I -B -S "$R/generate.py"
~~~

Expected header SHA-256 is
`28520f8f2b04b149c90ed10c53a32b9b552c69bfc36c4483b8e4984db4de11c6`.
The generator pins the [AC-02 plan](../../docs/prefill/project-cycle2/evidence/ac-02/data/records/plan.json)
and [latency reader](../ProjectCorrectLatency/latency.py). That reader
binds the archived index, all 20 observations, the verified summary,
the original score function and the clock and sampler validators.
It replays both score predicates for this fixed token alphabet.
The optional full-tokenizer check remains in the
[latency tests](../ProjectCorrectLatency/README.md).

## What the fields establish

* The plan declares Apple M5 Pro and AC power. Both power observations
  agree on every attempt. The [registered collector](../../scripts/long_context.py#L126)
  obtained RAM from `hw.memsize`. Every row records 51,539,607,552 bytes,
  the [documented 48 GiB configuration](../../docs/prefill/project-cycle2/README.md).
  No independent hardware attestation is available.
* The checkpoint identifier hashes the ordered ten input digests with
  [big-endian length framing](../../scripts/project/registration.py#L35).
  The tokenizer identifier names `tokenizer.json`. Each route uses its
  timed plan binary. The config hash is SHA-256 over that complete plan
  variant, including build, binary, headers and settings, in sorted compact
  UTF-8 JSON with no trailing newline. The balanced width holds out one ID.
* The timed pair contains prompt and 64-prediction digests for each
  known synthetic task. The current route marker is SHA-256 of the
  compact JSON marker array. The original emitted an empty array.
  These identities limit replay to the observed configuration and data.
* Each row covers two documents (`points`) in both orders, four timing
  pairs with zero reuse. Nanoseconds are **totals per arm**, including
  failed answers. A win means strictly lower TTFT. All 64 forced IDs per
  request agreed. Only the separate dictionary diagnostics compared
  active cache digests. Score parity includes matching errors. Field
  counts cover one 16-field panel. Correct and truncated replies count
  all four timed requests per arm.
* The original and current sampled peaks are recorded separately.
  The timed G64 reader allocated 9,728 and 33,792 cache rows, verified
  on both arms. The [project planner](../../Sources/OscillaEngine/ProjectBudget.cpp)
  rounds the same prompt plus 64 predictions to 8,704 and 32,768 rows.
  A shadow comparison must account for the extra 1,024 rows (45 MiB)
  on both quota checks. It cannot transfer the timings to the project reader. Rounding recorded GiB up to bytes agrees exactly with the
  [sampler reconstruction](../../scripts/first_read/memory_samples.py#L23).
  Sample counts exclude diagnostics. Cadence and peak verification cannot
  rule out higher usage between samples. Recorded swap-out deltas were zero.
