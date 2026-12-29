# Should the reader wait for every optional projection?

**Keep the current route.** The 8K four-cut configuration failed both the completion and lifetime-memory conditions. A pending-only check at evaluation entry would miss every additional pickup in the recorded traces. A narrower optimization is testable only when the issuing authority can prove the foreground window has closed.

Run from the repository root with Python 3.10 or newer.

```sh
P='Review/docs/prefill/project-cycle2/evidence/p-poll-8192-01'
python3 -I -B -S Research/PollingWindow/test_poll.py "$P" -v
python3 -I -B -S Research/PollingWindow/audit.py "$P"
```

`audit.py` pins the approved index, plan and seal and follows their file hashes, including the published verification and all 16 records. It checks delivery order, phase marks, progress clocks, final state links, holdings and the four peak comparisons. It relies on the original scorer for decoded quality and natural references. No credentials, models, other runs or collectors are required. Results contain no prompts or output IDs.

## Observations

The eight matched loaded pairs retained 48 correct jobs and 48 exact active states. All 1,008 delivered IDs count. The extra cuts won six scheduled comparisons, including four pickups that improved all four timing intervals. There is no idle arm and no tail qualification.

| Mean in ms | Fine | Four |
| --- | ---: | ---: |
| Scheduled to visible | 201.466 | 190.491 |
| Submitted to visible | 193.949 | 182.393 |
| Submitted to pickup | 16.826 | 5.937 |
| Pickup to visible | 177.122 | 176.455 |
| A begin to first ID | 9,623.233 | 9,831.332 |
| B begin to first ID | 2,658.697 | 2,770.807 |
| Common start to last ID | 14,535.482 | 15,233.790 |

A first rose 2.162%, B first 4.217% and overall completion 4.804%. The limit is 3% on each. One pair accounts for 4.880 s of 5.586 s of additional time. Across all pairs, 3.130 s of that difference accrued between first and last IDs of A and B, after their instrumented prompt work. This identifies the clock interval only. Neither thermal effects nor the cause of a memory rise can be inferred. The maximum lifetime footprint increased **98,058,168 bytes** and maximum lifetime RSS **376,832 bytes**. Sampled process maximum decreased 15,597,088 bytes and MLX peak was unchanged. Keep the four gates separate. The largest footprint and RSS came from different processes.

## What the timestamps rule out

The loop in `Review/Research/ProjectPromptPolling/stage.py` evaluates each extra projection **before** checking for a ticket. `Projections.swift.in` records the entry marker before reading allocator counters, evaluating the graph and synchronizing the stream. In all four additional pickups the receipt arrived inside this interval, 5.284–9.267 ms after entry. The interval from the previous empty poll to entry totaled 10.364 ms across 222 optional A evaluations, out of 2,651.670 ms from the preceding poll to the optional poll. These are censored host intervals. They do not identify GPU commit time, predict arrival probabilities or price synchronization in isolation. Skipping an evaluation can change all subsequent timings. A precheck at entry alone cannot explain the four recorded wins. Unbounded asynchronous submission could simply move the wait into the GPU queue.

The previous `ProjectPromptPolling/opportunities.py` subdivides gaps hypothetically. This check uses actual receipts and charges all recorded work. The generation checks in `ProjectGenerationInterrupt` and `ChatTailControl` concern unsubmitted predictions and do not describe this lazy prompt graph. `ProjectInboxRetirement` demonstrates why an empty queue alone cannot rule out a later valid sender.

## Smallest separate experiment

All chats returned before B began. Each four-mode B still ran 78 extra evaluations, 624 total. The useful question is whether these synchronization points can be spared **after a genuinely single-use foreground subscription has ended**. Their full elapsed evaluation times include necessary tensor computation. No such time is counted as removable.

`window.py` is a CPU reference for a serialized host decision. Only the original owner, A/B batch and immutable grant generation with one served receipt, a joined producer, and authoritative exclusion of further foreground issuance until B returns can select the existing fine schedule for B. The host must bind these events and the schedule decision under the inbox mutex. Keep the inbox open for B's own authorization. Do not close an interactive user's channel to qualify. An open or renewable subscription keeps four. Stale or repeated decisions abort the experiment. No admission or capacity is granted. The export lacks an issuance-closure proof, so the policy is unapplied here.

Even subtracting the entire observed B first-ID difference from completion leaves **1.201 s across eight pairs** above the original limit. This is an arithmetic sensitivity check, with no forecast for an unobserved arm. If the host already has a sealed single-use subscription, compare the conditional mode against the same fine reference in a fresh balanced study. Keep all deadlines, both visibility clocks, exact ID and cache checks, 2,560 MiB KV, ordinary cancellation checkpoints, first and last delivery constraints, strict sampled limit below 12 GiB and all four maximum gates. Challenge an open sender arriving during B, including renewed and revoked grants. A real app needs continued interactive arrivals and independent matched-idle validation. The recorded failure remains a hold.
