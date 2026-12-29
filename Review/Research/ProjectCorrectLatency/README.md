# How long until a correct answer?

**AC-02 cannot establish a winner on completed answers.** At 8K, both
arms got the dictionary right twice and the logbook wrong twice. The
timing intervals for the correct answers overlap. At 32K neither arm
completed a correct answer. Each arm stopped with an incorrect dictionary
reply twice and ran out of IDs on the logbook twice.

Each row covers **four fresh requests**, two documents in both run orders.
The field counts include both repeats. Counting each document once gives
15/16 at 8K and 4/16 at 32K for both arms. The four separate dictionary
cache audits contribute no timing or additional answers.

| IDs | AC-02 arm | Correct / wrong at stop / truncated | Fields | First ID, s | First text, s | Forced ID 64, s | Correct stop, mean bounds in s |
|---:|---|---|---:|---:|---:|---:|---:|
| 8,192 | original | 2 / 2 / 0 | 30/32 | 10.320474 | 10.320536 | 12.676 | 10.355–12.715 |
| 8,192 | current | 2 / 2 / 0 | 30/32 | 8.254597 | 8.254654 | 10.481 | 8.323–10.583 |
| 32,704 | original | 0 / 2 / 2 | 8/32 | 54.255506 | 54.255570 | 57.258 | no success |
| 32,704 | current | 0 / 2 / 2 | 8/32 | 45.091262 | 45.091322 | 47.977 | no success |

## What the clocks support

The three point means use every request. TTFT still uses the
[original AC-02 comparison](../ProjectAC/README.md) with a loaded model,
prepared IDs and zero reused tokens. The research probe in `oscilla/Command.swift`
times the first ID, first nonblank text callback and last ID. It stores
the last interval as 63 divided by seconds from first to last ID. Replay
recovers that entire span, rounds the endpoint to host nanoseconds and
requires the reconstructed clocks to reproduce the recorded rate exactly.
No fraction of the span is assigned to an intermediate ID.

The fixed stream in the research build of `OscillaSessionKit/Oscilla.swift`
contains 64 IDs even after a stop. Correct dictionary replies contain
55 answer IDs, stop at ID 56 and continue for eight more. The first
nonblank text callback falls before this stop, and the final forced ID
comes after it. Averaging those two endpoints **over successes only**
brackets the missing stop clock on the forced runs. The bounds are
rounded for display. They cannot predict a separately run natural-stop
policy. No full-answer display or UI clock was captured. A null mean
denotes unavailable timing, including when no request succeeded.

## Reproduce offline

From the research root, use standard Python 3.10+.

~~~sh
R=Research/ProjectCorrectLatency
python3 -I -B -S "$R/test_latency.py"
python3 -I -B -S "$R/latency.py"
~~~

`review()["lengths"][size][arm]` returns the summary and a list of
`records` in registration order. Each row links the original trial name,
prompt and full prediction hashes, the first stop ordinal (one-based),
score, timing and sampler observations. The measured route markers
survive. Fallback counts are unavailable. All 401 process samples
were below 12 GiB with zero recorded swap-out pages. A sampled peak
does not constrain every instant between polls.

The checker pins [the AC-02 index](../../docs/prefill/project-cycle2/evidence/ac-02/index.json),
its plan, 20 raw records and verified report. It uses the plan's exact
`scripts/long_context.py` scorer and the clock and sample readers in
`scripts/first_read/{schedule_verify,backend_verify,memory_samples}.py`.
For the frozen answer alphabet it preserves digits and spaces, replacing
label and punctuation tokens with nonnumeric markers. This reproduces the
two score predicates on these streams, including the truncated log. Every
score must match the recorded values. This restricted projection cannot
decode arbitrary text. A complete answer needs the exact eight codes in
order and a stop. Digits after the first stop never earn credit, though
all 64 IDs must agree across paired arms.

The [project review](../../scripts/project/second_review.sh) also runs the test with `--tokenizer "$TOKENIZER"`. It verifies the file digest in the AC-02 plan and compares all scores from full decoding with the offline results. The interactive report gives the median of the four recorded per-request generation rates for each arm and length. Each rate includes the 63 forced intervals after the first ID.

For later studies `completion(ids, exact, first_id_s=..., stop_s=...)`
accepts real stop times with an independently verified strict score.
Pass `first_text_s` only for synchronous answer-prefix callbacks. With no
stop clock, pass `last_id_s` to obtain bounds. Without either endpoint,
keep the success count and leave its latency unavailable.
