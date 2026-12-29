# Reporting limits for the matched backend study

Use the sealed [observer replay](../ProjectBackendObserver/replay.py) and its [ClockAccuracy scorecard](../ProjectClockAccuracy/score.py) for the same registration and evidence. Authenticate them before calling this offline reporting step. It checks the schedule, slot dispositions and cost joins. It cannot authenticate the supervisor or reconstruct a lost guard result.

## Outer evidence

Keep a separate ledger, outside the sealed observer directory. Replace the example pin with the registration SHA-256. The optional first entry reflects the specific supervised shell that exited successfully only after all three commands and status checks passed.

```json
{"entries":[{"first":0,"kind":"set_e_prefix","last":2,"returncode":0},{"kind":"slot","returncode":0,"sequence":3}],"pin":"<registration SHA-256>","schema":1}
```

* The prefix covers 0 through 2 inclusive, with one collective exit code. Individual return codes stay null. If no evidence exists, use `"entries":[]`.
* Record actual outer exits for consumed observer **sequence** numbers from 0 through 47, in ascending order. The archive index repeats across policies. Never fill a hole from a child exit, saved receipt or apparent success. Preserve nonzero exits. Keep prelaunch failures that consumed no index in the private queue notes. A CPU exclusion may have an administrative return but earns zero measured executions.
* Store compact sorted UTF-8 JSON with one trailing LF. Retain its SHA-256 independently. The digest binds the submitted account and cannot establish who witnessed a return.

## Offline API

```python
import runpy
gate = runpy.run_path("Research/ProjectClockLimit/limit.py")
# For the recorder, gate["encode"](ledger) gives the bytes and gate["digest"](ledger) their SHA-256.
result = gate["review"](report, scorecard, ledger, external_ledger_sha256)
```

```sh
R=Research/ProjectClockLimit
python3 -I -B -S "$R/limit.py" "$REPORT" "$SCORECARD" "$LEDGER" --ledger-sha256 "$OUTER_SHA"
python3 -I -B -S "$R/test_limit.py" -v
```

The report requires only Python's standard library. Tests use the observer's synthetic helpers, the scoring sources and their public frozen fixtures entirely in memory.

## Interpretation

Each row keeps the original observation. `outer` separates passed, failed, unknown and unobserved. `outer_source` distinguishes the batch from individual exits. `groups[key].observation` is the complete unadjusted scorecard group. Its rates remain descriptive. All known attempt durations, including failures, remain charged. Missing costs stay unknown. `guarded_valid` additionally requires external success. `guarded_correct` requires a visible exact answer ending at a stop as well. An exact capped response earns no completion.

The twelve comparisons keep lengths and forced versus natural policies separate. Order is reported for scheduled tasks, attempted pairs and jointly correct guarded pairs. Even a two versus two split can confound task with order. No task has a reversed pair within a policy. The original and MLX-LM paths differ in cache handling, and llama.cpp uses another weight quantization and cache. The historical 32K MLX-LM exclusions yield no timings. Every comparison remains descriptive, with blockers listed and no favorable timing ranking, deployment credit or UI latency claim.
