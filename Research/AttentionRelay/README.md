# Does separating score production from PV hide enough latency?

**One conditional 32K operator screen, disabled. Keep 8K on stock MLX.**
The first experiment worth considering is an independent recurrence handoff
on full, unshared G64 prefill. It does not remove matrix operations. It
allows two different slabs to be in progress without keeping two score
tiles live in one SIMD group. No Metal compilation, hardware timing,
model use, request authorization or changes to the reader are part of this
package. The in-memory source composition is verified. Metal legality,
register allocation, progress and numerical equivalence remain untested.

## What changes

The public resident generator in scripts/first_read/m5_attention_next_source.py
retains one 16-row Q panel per SIMD group. m5_core_stage.py separates the
complete 32-key slabs and the length/causal edge. M5AttentionNext.swift
expands earlier G64 K/V once, keeps the current BF16 rows and calls the
resident loop. The proposed operator still uses this actual converter.
It reads the same six arrays with physical pitch 33,792, the same original
causal offset and the same token-major K/V at pitch 1,024. Q and output
positions remain those of the original 64-row tile.

For each original threadgroup, issue **two** physical threadgroups of 128
threads. The original tile is floor(physical_x / 2). The original logical
SIMD group is 2 × (physical_x mod 2) + (physical_group mod 2). Groups 0
and 1 produce. Groups 2 and 3 consume the corresponding 16-query panel.
The two physical threadgroups share no state.

* At tick t, a producer computes slab t with all eight original ordered
  QK updates, scaling, masks, max and exp. It writes its lane's 16 FP32
  probabilities and two rescale factors as words into bank t mod 2.
* At that tick a consumer reads slab t−1 from the opposite bank. It
  updates the denominator, rescales O and applies both K16 updates to
  every PV output in original order. Only consumers normalize and store.
  The next max depends on the prior max. It does not depend on the prior
  denominator or O. Those recurrences stay on the consumer.
* The same group-uniform fence runs before each tick after the first.
  Publication precedes reading, and the reader finishes before the second
  subsequent write. The final tick only drains. The original final
  rendezvous precedes producer return. No divergent midpoint barrier
  remains. A single bank permits a read/write race.
* Both banks together use 9,216 bytes per threadgroup. This adds
  7.515 TB of logical on-chip reads plus writes and 408,442,320 group
  rendezvous across 39 layers. Dense K/V references remain 26.718 TB.
  None is a hardware traffic counter. The compiler may serialize branches,
  allocate the union of both register sets, or spill. Both roles compete
  for the same matrix unit.

The distinction matters. ProjectLookahead kept two score tiles per
worker and lost 73.55%. ProjectAdjacent shared dense K/V between query
blocks and lost 49.32%. The published synthetic trials pairedattn-01,
fragments-01, slabs-01 and stag-01 lost 183.76%, 30.58%, 1.12% and
0.003% respectively. Staggering moved scalar work past a barrier inside
the same slab. Here every worker has one persistent role, and only a tiny
FP32 packet crosses roles. No query bands, remapped operands, history
pruning, independent softmax merges or changes to precision enter the test.

## Decision from published records

The AC-02 first-ID means include wrong answers. The command intervals
come from the separate earlier dictionary profiles in ProjectHistoryBudget.
Use both the time excluding overlap with other commands and the full
command union. Keep conversion, first chunk, layer 39 and last singleton
charged. The combined operator must save at least 10%, and a whole
request follow-up would require at least 3% of the current first-ID time.
The table transfers the larger of those two cuts to each older profile.
No observed wait is attributed to the new design.

| Quantity | 8,192 hypothetical only | 32,704 candidate |
|---|---:|---:|
| AC-02 observed original → current seconds | 10.320 → 8.255 | 54.256 → 45.091 |
| Useful QK and PV after the first chunk, trillion ops | 25.121 | 425.454 |
| Earlier attention seconds | 1.040–1.041 | 15.633–15.981 |
| Required cut on conversion + attention | 23.61–24.26% | 10% |
| Required attention TOP/s including softmax | 32.15–32.17 | 29.64–30.30 |
| Time left after pricing padded products at hot helper rates | 0.0038–0.0044 s | 0.904–1.217 s |
| Minimum logical exchange rate if fully serialized | 101–116 TB/s | 6.17–8.31 TB/s |

The previous repeated-operand helper rates of 32.93 and 32.16 TOP/s are
sensitivity inputs, not silicon limits. The last two rows grant those
rates to all padded QK and PV and charge all other work to the remaining
time. Hiding the exchange changes that estimate. No available counter
measures the portion already hidden. At 32K the isolated 10% hurdle
projects to 1.59–1.63 s of a different 45.09 s request. Even free
resident attention leaves 29.07–29.41 s against a 21.70 s target.
At 8K the corresponding idealized residual time is too small to justify
changing the installed path. No short time is credited.

## Portable validation

Run from Research/AttentionRelay using Python 3.11+ and the repository’s
Review directory. The work.py report pins 14 published dependencies.

~~~sh
python3 -I -B -S test_relay.py -v
python3 -I -B -S test_panel.py -v
python3 -I -B -S work.py | shasum -a 256
~~~

Report SHA-256 is d177c926b11fcd9a80cc87cb8777fe2cab73f5a59d5c6f8053693339fc96b25b.
The CPU checks cover all legal rows and masks, every physical bank word,
both possible relative issue orders, the 1,022-slab final query, signed
zero and subnormal transfers, and faults in the live transition, bank
count, causal position and payload. oracle.py compares a sparse synthetic
scalar FP32 recurrence with an independently addressed producer and
consumer. Synthetic lane ownership, exponentials and summation are not
an emulation of NAX. Exact GPU checks remain mandatory.

## Source contract for the coordinator

No driver executes here. Future private composition takes exactly two
authenticated original m5attnl source byte buffers. It returns three
additional Swift files in memory, never changing the two originals.

~~~python
import runpy
api = runpy.run_path("panel.py")
extra = api["compose"](header_bytes, bridge_bytes)
result = api["replay"](raw_child_stdout, externally_saved_sha256, paired=True)
~~~

| File | SHA-256 |
|---|---|
| M5AttentionNextSource.swift input | 7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040 |
| M5AttentionNext.swift input | 448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd |
| M5RelaySource.swift | f622b1b2f49118004f51e033811689f077df16de6cdc6eb0bcbfaa4c3f389db6 |
| M5Relay.swift | 4b095d052966ee200195156c06b9ae6936aa2d78f2414f84f73bb41c0eae8c0b |
| RelayBench.swift | fdac629061c892de6325036f93ba919b3522ae05865190b0d8152fa1a7adc2db |

Only those five Swift files comprise the future synthetic test. The driver
comes from the public M5AttentionNextBench.swift and preserves its source
seeds, ordinary MLX oracle and synchronized timing interval. Use the
reviewed isolated Release toolchain, the pinned 22 objects, headers, MLX
modules and bundles separately authenticated by the coordinator. Retain
the generated vendor material privately. The operator identifier is the
SHA-256 of the first four ASCII hex digests in table order. It does not
authenticate the executable. Pin the driver, stage, generated bytes, actual
executable, raw stream, registration and terminal separately.

The child is disabled without OS_RELAY_ATTENTION=1, OS_REQUIRE_POWER=1,
OS_CORE_QUEUE=1 and OS_LOCAL_M5_QUEUE=1. These flags provide no custody.
The coordinator must independently supervise one exclusive, time-limited,
one-use pilot, including build, source checks, AC, no swap-outs, pressure,
strictly below 12 GiB, clean exit and reaping. Preserve every unsuccessful
attempt and partial stream. Do not infer any of these facts from parser
success or MLX counters. Stop on any discrepancy.

* **--synthetic-audit** performs 18 deterministic geometries, 12 invalid
  guards per geometry, every converter word, three actual short fallback
  checks, 15 detached traces and 30 full long warmups. Only after all 18
  geometries and 15 traces can the audit_end event appear. Use paired=False
  for this mode. No timed samples are accepted.
* **--synthetic-audit-then-pairs** always repeats the complete audit first.
  It regenerates each long fixture, verifies the original inputs and
  independent oracle checksums before and after, and warms both operators.
  Every timed sample includes converter, graph construction, attention,
  evaluation and GPU drain. Output checks follow immediately. Order is
  AB BA BA AB BA AB AB BA with A resident and B relay. There are 240
  timed outputs across 15 long shapes with 2,511,585,280 checked BF16 words.
  Full independent comparisons count every mismatched and nonfinite word.
* The audit compares 417,680,640 FP32 words and 2,209,280 phase tags for
  the final 64-row tile of one rotating head per long shape. It observes
  QK and PV K16 prefixes, scaling, max, probabilities, factors, sums,
  rescaling, normalization and the packet received by the consumer against
  the original payload. Candidate bits are inverted. This is separate
  instrumentation, with no direct FP32 claim on the uninstrumented kernel.
* The parser rejects changed digests, nonfinite numbers, duplicate fields,
  truncation, mismatches and changed order. Preserve raw failures even when
  parsing raises. A completed timing screen requires 10% off the sum of
  shape medians, lower sums in both order strata and no shape with larger
  maximum MLX growth. A failed time or growth test remains visible.
  operator_math_pass_only provides no timing approval or route grant.

Only after independent review could a separate G64 first-read build
substitute the resident branch of M5Unified.historyAttention. The existing
switch is visible in scripts/first_read/project_panel_stage.py. Validate
the exact registered route, fresh state, pitch, tensor layout, device and
resources before mutation. Require exactly 585 long history calls and
39 tails. Preserve original append and cache ownership. Unsupported
requests keep the ordinary reader. Abort on failure after a write.
Require reversed controls for each previously cleared dictionary and
logbook, original scores including misses, every forced ID, all active
prompt and final KV bytes, and full request accounting. No shared
session, K32, release or 8K improvement claim follows from this study.
