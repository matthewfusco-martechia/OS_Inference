# Comparing the first nine M5 Pro memory samples

**The sign of the memory difference changes with the observation window.**
The interrupted read's largest process estimate was 26.91 MiB lower when
compared with all 14 samples of the completed read. Restrict the comparison
to the nine positions both recorded and its maximum was 8.25 MiB higher.
Both maxima are sampled lower bounds. Neither comparison establishes a
memory saving.

## Question and evidence

Does a persistent excess of mapped wired bytes distinguish the 8K read
that stopped on paging? Replay the [completed fresh request](../FallbackAdmission/README.md)
and the [interrupted fresh request](../FreshPaging/README.md) published by
revision `6d254dd`. Both used AC power, an M5 Pro with 48 GiB, Qwen3-14B
4-bit, 8,192 prepared IDs, zero planned reuse and the original allocator
limit in separate instrumented studies. Each admission window had 57%
reported system memory availability at both ends. Immediately before
dispatch, the system had 236.02 MiB more wired memory in the interrupted
study. This system reading predates the process samples.

The first fresh request passed prediction, stop, active state and answer
checks. Its fallback admission failed on 99% GPU activity. The other fresh
request stopped on 36 system swap-ins, without a completed answer or
fallback launch. Preserve both holds. No new model ran in this review.

## Observations

All differences below use interrupted minus completed. Sample times are
relative to the start of each process. Pair each ordinal only when both
end times are each other's unique nearest neighbour. The largest end
time separation was 48.48 ms. Only the first six collection windows overlap
on these relative clocks. Even overlapping windows can capture different
stages of GPU work.

| Sample | Process estimate difference (MiB) | Wired outside mapped files, difference (MiB) | Relative windows overlap |
|---:|---:|---:|---|
| 1 | +715.28 | +706.91 | Yes |
| 2 | +24.19 | +2.09 | Yes |
| 3 | +63.03 | +55.50 | Yes |
| 4 | +8.23 | +0.03 | Yes |
| 5 | +8.23 | −21.34 | Yes |
| 6 | +8.23 | +21.41 | Yes |
| 7 | +8.30 | −21.64 | No |
| 8 | +263.84 | +244.97 | No |
| 9 | +8.25 | −272.50 | No |

Mapped wired bytes matched at every position. The first two samples had
5,354,389,504 bytes each and the following seven had 8,307,916,800.
The estimator takes the larger of total wired bytes and total resident
bytes plus the positive excess of mapped wired over mapped resident bytes.
Here each estimate difference equals the difference in resident bytes
outside mapped files. Total wired values can move in the other direction.
Adding these counters would double count memory.

## Decision

The proposed mapped-wiring difference is absent from these observations.
The large gap near one second shrank by the next reading. The traces do
not resolve a brief transient between samples, allocation ownership, the
cost of observation itself or the cause of paging. The studies used
different instrumentation and were never a randomized pair. Do not use
the first reading as a steady overhead estimate or infer a safe limit
from either run.

Keep the original admission limits and the fallback. Wait for a stable
lower-pressure window for the unmodified fresh and empty-archive pair.
Require both answers, clean exits and full memory coverage under one
owner. If a further diagnosis is necessary, compare existing phase markers
with sample intervals before proposing a memory intervention.

Run `python3 -I -B -S align.py` and `python3 -I -B -S -m unittest discover -s .`
in this directory. The analysis verifies both public records using their
original checks, keeps the unmatched tail separate and refuses ambiguous
matches. It has no access to the private run evidence or the device queue.
