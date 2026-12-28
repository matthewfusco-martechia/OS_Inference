# End-to-end BF16 merge screen

Use the sealed output from ProjectShuffleRun. From the repository root, run the offline checks with Python 3.10 or newer.

```sh
python3 -I -B -S Research/ProjectShuffleReview/test_review.py
python3 -I -B -S Research/ProjectShuffleReview/review.py "$FOLDER" --pin "$PIN" --stamp "$STAMP"
```

The command validates the registered collector and overlay, replays the sealed archive, then calls `review(plan, rows)`. A caller with an existing sealed replay may invoke that function directly. Use `verify(folder, pin, stamp)` for both steps. Keep this folder, the collector and its replay dependencies, the overlay stager, the aligned verified report and its two raw comparison files, and the shuffle-01 verified report. No device or model is needed for replay.

The 15 fresh processes share one executable. The first three request the candidate at 16K, 42 and 32,768 IDs. Only the first must dispatch it. The two other inputs check that the ordinary path stays active. Six subsequent 16K pairs alternate order, starting with reference first. Every output, including the 450 coding IDs, must reproduce the archived streams. Both long prompts reached the first stop on ID five. **59 of 63 decode intervals follow that stop.**

For each 16K timing pair, subtract the candidate's time per generated ID from the reference's. Positive savings are faster. Divide the interval from the first to the last callback by 63. The two orders each have three pairs. Show both separately and report every mean after removing one pair. First-ID and forced-completion changes use candidate minus reference in milliseconds.

The historical five-pair medians were 24.343237327920118 IDs/s on Oscilla and 25.142354865881252 on MLX. The historical scale for a meaningful improvement is

```
1,000,000 × (1 / median_OS − 1 / (0.97 × median_MLX)) ≈ 75.539887 µs/ID
```

Advance only if all six strict decode comparisons improve, both the mean and median savings reach this scale, and both order means and every leave-one-out mean remain positive. Invalid, incomplete or inconsistent traces cannot advance. The synthetic test checks gate behavior without producing any observed performance data.

This is one repeated input on a fixed machine. Prelaunch load snapshots do not characterize in-process contention. The time offsets come from the same reported clocks and rate. The dispatch counters establish aggregate route use, with no observed per-layer KV digests. Peak footprint and RSS are distinct measurements. A pass supports trying a fresh official comparison only. The original 16K speed and live follow-up latency failures remain. There is no contemporaneous MLX ratio, natural-stop speed, latency distribution or release decision here.
