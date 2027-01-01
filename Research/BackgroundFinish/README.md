# Where the two background completion overruns occurred

**Keep the combined scheduler on hold.** The two misses occurred in
different parts of the request. Both merit a matched repeat. A shorter
chat callback alone would leave substantial delays unexplained.

## Replay

The [earlier comparison](../AuthorizedPrefix/README.md) found two
groups more than 10% slower with chat priority turned on. We tested
whether the added time fell mainly between the chat request and the end
of agent A's generation. The [8K](../../Review/docs/prefill/project-cycle2/evidence/c-screen-8192-02/verified.json)
and [32K](../../Review/docs/prefill/project-cycle2/evidence/c-screen-32704-01/verified.json)
screens are archived M5 Pro Qwen3-14B studies with natural stops. No new
model ran. All figures below are measured elapsed intervals from those
screens, with times in seconds rounded for display.

| Scenario | Sharing only | Sharing with priority | Change | Chat visible wait |
|---|---:|---:|---:|---:|
| 8K long chat after prediction 8, positions 23 and 24 | 15.659 | 20.895 | +33.44% | 5.874 to 1.456 |
| 32K short chat after 250 ms, positions 16 and 15 | 118.419 | 139.547 | +17.84% | 117.954 to 0.271 |

The original finish clock runs from group arrival through the **last
output of any of the three tasks**. The table below partitions that clock
into non-overlapping intervals. Positive differences mean the priority
run spent longer. Handoff includes any remaining work after A's last
prediction until the second request begins. Remaining output includes
any queued chat still outstanding after the second request's last token.

| Priority minus sharing alone | 8K | 32K |
|---|---:|---:|
| Arrival to chat due | +3.478 | 0.000 |
| Chat due to A's last prediction | +2.097 | +5.186 |
| Handoff to second request | +0.030 | +0.109 |
| Second request begins to first prediction | +0.915 | +16.012 |
| Second request generation after first prediction | +0.334 | +0.951 |
| Remaining output | −1.619 | −1.129 |
| **Total** | **+5.236** | **+21.129** |

- At 8K, 66.4% of the excess had accumulated by prediction eight, when
  chat became due. Both runs reused 6,144 rows on B. Check A's progress
  before interruption separately in the repeat.
- At 32K, 75.8% of the excess was in the second request's wait from
  dispatch to first prediction. Both runs deferred that unrelated request
  and reused zero rows. This interval includes all dispatch-to-token work.
  It cannot isolate a particular kernel. Agent A's answer was wrong in both.

## Memory and interpretation

The two priority runs above were the only ones among the 16 priority
groups with a nonzero combined swapped-or-compressed process sample.
Their highs were 30,195,712 and 65,585,152 bytes. All 16 sharing-only
groups had zeros. The same counter also appeared in other configurations,
at 8K index 25 and 32K indices 5, 6, 10 and 14. The registered traces
reported zero swap-outs. A combined process reading cannot establish
disk paging or a causal link. Preserve all observations in the comparison.

Each timing comparison has one run per condition. Order and system load
could contribute to these differences. Use both orders with the existing
power, no-swap and memory rules on a qualified device. Keep the 10% limit,
include failed runs and require correct independent answers before claiming
a service gain. Neither group supplies fresh-read, cache-hit or p95 credit.

## Checks

From this directory run `python3 -I -B -S analysis.py` and
`python3 -I -B -S -m unittest discover -s .`. The replay checks both pinned
indexes, all 84 process records and the original verified scores. It checks
the 96 matched group requests against their natural solo IDs and active
cache digests, and requires exact nanosecond totals for every pair. The
32K solo error remains visible in all 16 corresponding groups. The replay
uses existing scores without retokenizing or regrading. It cannot verify
the original physical environment or confer launch authority.
