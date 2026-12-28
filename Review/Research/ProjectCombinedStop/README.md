# Excluded 8K combined screen

This [read-only checker](review.py) accepts exactly the sanitized evidence for
c-screen-8192-01. It pins the registered plan and the complete 72-file inventory.
Those files are plan.json, the 35 completed JSON records and 36 start markers
through 35.started. It rejects extra data, including private stderr, a fabricated
completion and a shortened plan. The [original verifier](../ProjectCombinedCheck/study.py)
rebuilds the full schedule with the approved tokenizer and checks the completed
prefix against its controls, ownership, active caches, admission, callback and
process clocks. No elapsed times or partial switch comparisons enter the output.

From project-cycle2, use the same local Python environment with tokenizers 0.22.2
and the same tokenizer.json as the combined registration.

~~~bash
D=docs/prefill/project-cycle2/excluded/c-screen-8192-01
PIN=d10e79eb1081fb2f3e656e944deaf64ff4a2002d1a0fd140c5d265d39d485559
R=Research/ProjectCombinedStop
"$PY" -I -B "$R/review.py" "$D" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R/test_review.py" "$D" --tokenizer "$T" -v
~~~

The callable review(folder, pin, tokenizer) returns exclusion details. The
exclusions index supplies completed, scored and files separately. The tests
create disposable copies of only the allowlisted files. They can also take the
original capture directory as their source without opening private logs.

## What survived

Ten controls and 25 loaded processes completed, yielding 1,993 IDs and 85 active
state audits. The loaded observations matched the independent controls on 1,575
IDs and 75 states. All 85 answers scored exact. The completed records show no
foreign output, deferral, missed poll or observed 12 GiB breach. The maximum
sampled resident estimate was 11,766,695,688 bytes and maximum KV admission
was 990,904,320 bytes. Samples can miss transient peaks.

The system swap counter was unchanged inside all 35 completed processes.
It increased by 16,910 pages between 26 and 27 and by 31,602 between 33 and 34.
These system-wide deltas cannot identify the process responsible. The operator
reported that swap protection stopped capture at index 35. The retained marker
establishes that this command started. It carries no result, cause or swap count.
Six later commands have no start marker.

**This attempt cannot qualify.** Preserve it unchanged and separate from scored
evidence. A new attempt needs its own registration and all 42 commands from the
start. Retain the original in-process guard. A separate prelaunch check can
record changes since the previous process and wait for stable pressure and idle
conditions before launching the next job. Preserve any subsequent aborted
attempt even if a later screen completes.
