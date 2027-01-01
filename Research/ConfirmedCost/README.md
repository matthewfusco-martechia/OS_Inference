# Compact projections lose in both run orders

**Retire the 32-column projection and relay combination.** It took
74.37% and 74.49% longer than the original staged control. All 344
output digest checks matched and all 200 dependency gaps were
nonnegative. This comparison used synthetic tensors on an AC-powered
48 GiB M5 Pro. It produced no model, document or first-token measurement.

![Timing of four windows including down, gate and up waits](time.svg)

## Question and decision rule

Can a smaller threadgroup allocation and two queues together reduce the
elapsed cost of two 2,048-row chunks through two layers with causal
attention? The staged control uses 64 output columns. The relay uses
32 and pairs ready projection and attention work. Each window has 52
command buffers. The control submits 52 groups and the relay 38, with
14 paired groups. The candidate had to preserve outputs, satisfy every
guard, increase the fraction of attention overlapping projection and
reduce elapsed time in both orders. This experiment changes both
arithmetic execution and scheduling. It cannot isolate either effect.

| Order | Control | Relay | Relay minus control | Extra down wait | Extra gate/up wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control first | 241.356 ms | 420.845 ms | +179.489 ms | +89.524 ms | +70.143 ms |
| Relay first | 232.244 ms | 405.253 ms | +173.009 ms | +88.450 ms | +73.135 ms |

Down and gate/up comprised 89.0% and 93.4% of the net increase in wall
time. The wait associated with attention fell by 13.0 and 13.1 ms.
The down wait was the largest increase in each order. These waits include
time blocked on previously submitted work. They cannot isolate a kernel's
cost. The individual down pass also showed the largest increase in
measured GPU interval union.

## Where the time went

The fraction of measured attention intervals that overlapped projection
rose from zero to 72.77% and 75.13%. The projection interval union more
than doubled. Intersecting GPU timestamps do not establish simultaneous
instruction issue. The replay keeps GPU ticks separate from host nanoseconds.

Even perfect alignment of each of the 14 pairs at unchanged control
durations could cover at most 5.21% and 5.38% of the control GPU span
under the fixed schedule and unchanged gap assumptions. This estimate
uses the shorter active interval union in each pair. The longer measured
relay intervals can create more overlap while taking longer overall.

Threadgroup storage fell from 18 KiB to 4 KiB per group. Group count
doubled from 104,448 to 208,896 per window. Logical activation reads
rose from 84,557,168,640 to 169,114,337,280 bytes. Both arms unpacked
42,278,584,320 coefficients. These are logical counts. Physical memory
traffic, occupancy and spill costs remain unknown.

## Scope and first failures

The [previous CPU clock stop](../ConfirmedSchedule/) remains rejected.
The new host also checks pre-wait status, command queue and device
identity and retains the original clock tuple on a timing failure.
Both arms pay for those checks. The positive clock and resource
requirements are unchanged. Two stale offline fixture expectations
for the host length and predecessor were corrected before build
registration. The revised build scope passed 23 checks.

A separate pre-registration window stopped after four swap-ins. No
request was issued. A new five-minute observation and separate one-use
ticket preceded the comparison. All eight final CPU samples were
94–100% idle with 0% GPU use. Swap counters stayed fixed. The child,
reap, supervisor, outer process and independent reviewer all returned
zero. Fourteen samples yielded a peak process estimate of 2,700,609,912
bytes (2.515 GiB). The peak covers the combined process. Per-arm memory
and between-sample peaks are unknown.

The four timed windows total 1.300 s including preparation, encoding,
waits and drain. Inter-window gaps total 3.144 s. Another 1.829 s
outside that span brings the grant-to-completion interval to 6.273 s.
We cannot split those last costs reliably between setup and final checks.
There was one pair per order and no full internal cast trace, tokenizer,
active model cache, quality test or throughput claim.

## Next decision

Keep the standard reader and MLX fallback. Screen one 64-column
down-projection implementation that shares packed loads between
lanes. Check the K16 accumulation sequence, intermediate values, casts
and output before timing. Reject spills or duplicated loads. Require a
repeatable win including attention in both orders before testing tails.

Run `python3 -I -B -S audit.py` and `python3 -I -B -S -m unittest discover -s .`
here. The [aggregate](observed.json) records per-window phase sums,
ready pairs and 14 memory samples. Sample columns are resident and wired
bytes for the process, then the same fields for mapped files. The estimate
is the larger of wired bytes and resident bytes plus any positive mapped
wired excess. The offline replay checks the published arithmetic and
decision, without access to private captures or executable files.
`python3 -I -B -S chart.py` reproduces the chart on standard output.
