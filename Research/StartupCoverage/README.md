# The first memory sample missed startup

**Startup process footprint is unknown.** The first measurement in
the [completed fresh leg](../FallbackAdmission/README.md) began 61.002 ms
after the pre-generation marker. The first pair in the [memory comparison](../MemorySampling/README.md)
differed by 715.28 MiB. That difference cannot establish the size of a
startup allocation. The [interrupted run](../FreshPaging/README.md)
preserves marker ordinals without corresponding phase timestamps.

## Evidence

We compared every recorded observer interval with the [six phase markers](../StartupExchange/README.md)
for the 8K Qwen3-14B diagnostic on the M5 Pro. The prior replay verifies
the input digest, sample sequence, outcomes and final release handshake.
The observer bracket includes the process query and accounting work.

| Interval | Duration (ms) | Complete observer calls | Time inside observer calls (ms) |
|---|---:|---:|---:|
| Process clock origin through pre-generation | 953.836 | 0 | 0 |
| Pre-generation through final audit | 11,470.198 | 13 | 342.066 |
| Completion signal through release | 302.803 | 1 | 26.657 |

The three intervals exclude gaps between phases. No observer call crossed
their boundaries. The pre-generation RSS high was 150,372,352 bytes. RSS
and the footprint estimator include different categories. The estimator
requires a mapped-file row and cannot be reconstructed from RSS alone.

The final observer call took 8.80% of the completion hold. Across the
last two calls, mapped wired bytes were unchanged and wiring outside
mappings fell about 427 MiB. Yet the process estimate rose by 459,328 bytes
to 10,194,290,320. Keep the terminal sample. The 2.98% of generation and
audit time spent inside the earlier observer calls is elapsed host time.
Device execution may overlap it. No throughput or memory saving follows.

## Decision

Preserve the original supervisor and limits. In a separately qualified
diagnostic require a complete startup observation before the recorded
pre-generation boundary, retain every missed or crossing interval and
charge any wait in full. Keep the fresh plus empty-archive qualification
unchanged. The earlier fallback refusal and interrupted comparison remain
on hold. This replay changes no launch decisions.

Run `python3 -I -B -S windows.py` and `python3 -I -B -S -m unittest discover -s .`
from this directory. The checks cover exact intervals, counter direction,
overlaps and invalid clocks. No new device measurements were collected.
