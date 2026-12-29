# A second arithmetic resource on the same M5 Pro

**Keep both current G64 readers.** No independent processor has demonstrated
the required reduction order, sustained concurrency, memory use or throughput.
This is an offline investment decision. CPU and Neural Engine rates, availability
and actual overlap remain unknown. There is no dispatch, build or grant API.

## What would have to be true?

| Zero-reuse prompt | 8,192 IDs | 32,704 IDs |
|---|---:|---:|
| AC-02 original → current first ID, s | 10.320 → 8.255 | 54.256 → 45.091 |
| 30% / 60% targets from original, s | 7.224 / 4.128 | 37.979 / 21.702 |
| Assigned to five joint stages, s | 7.746 | 42.874 |
| Everything else held fixed, s | 0.508 | 2.218 |
| Matrix-plan-01 control / rejected K64, useful TOP/s | 29.978 / 19.989 | 30.239 / 20.591 |
| Best joint split if a second unit matched the proxy rates, s | 4.603 | 24.186 |

The next table gives **additional independent useful TOP/s** needed in this
model. Each cell lists 8K / 32K. The last three rows charge 50 µs per stage
join, 39 / 156 ms per request. The assumptions are sensitivity cases.

| Scenario | Further 3% off current | 30% off original | 60% off original |
|---|---:|---:|---:|
| Arbitrarily divisible work, perfect overlap, no overhead | 1.008 / 0.961 | 4.684 / 5.869 | 34.902 / 35.480 |
| One fixed split, perfect overlap, aliased buffers | 4.045 / 3.837 | 8.983 / 8.915 | 41.511 / 41.056 |
| Same policy at 75% overlap and 2% GPU slowdown | 10.149 / 9.839 | 16.561 / 16.764 | 57.782 / 57.381 |
| Add explicit activation staging at 200 GB/s effective | 10.810 / 10.106 | 17.209 / 17.350 | 63.243 / 61.121 |

The first row relaxes the geometry in [SpeedFrontier](../ProjectSpeedFrontier/README.md).
For role time C, work W and helper rate R it charges C·W/(W+C·R), minimizing
over independent output fractions. The other rows choose one integer g=1…7
for every layer and stage. They minimize required rate over g **separately**
per scenario. At f=g/8, incumbent time G=C·(1−f)·(1+slowdown), helper time
H=W·f/R. Charge G+H−overlap·min(G,H) per stage. This assumes perfect linear
scaling under the split. The control and helper each keep whole outputs.
Every stage joins before the next. Independent full-width QKV calls and
separate short gate/up are grouped optimistically into one join each.

The [AC-02](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json)
means keep all four requests per arm, including wrong answers. Use the pinned
dictionary command intervals from SpeedFrontier. Assign each interval only
once, dividing overlap between selected stages and excluding overlap with
unselected stages. Transfer shares to the AC means. These prices include any
stalls charged to those commands. The tail, layer 39, final prediction, cache
writes and all other unassigned work keep their original cost.

For the second-unit proxy only, price the seven projections at the synchronized
[matrix-plan-01](../../docs/prefill/project-cycle2/evidence/matrix-plan-01/verified.json)
K16 control rate. It uses checkpoint weights and synthetic activations. Price
attention at the [hot](../ProjectArithmeticRates/README.md) 32.930 QK / 32.158 PV
GPU TOP/s, omitting softmax and streaming costs. This optimistic second device
would need to hide 55.9% / 66.3% of possible overlap for the 30% split g=2.
For the 60% split g=5 it needs 145.9% / 139.1%, impossible in that scenario.
Even its best perfect-overlap assignment, g=4, saves only 55.4% against each
original. These are conditional rates, neither a silicon ceiling nor new waits.

## Data path and capacity

For each group assign five query heads, one KV head, 640 O outputs, 2,176
matched gate/up channels and 640 down outputs. QKV projects 896 columns
per group. Keep every K term on one side, ascending K16 updates, affine4
group-64 unpack, original BF16 roundings, causal masks, current BF16 rows,
chunk boundaries and online FP32 softmax/PV updates. Keep RoPE, cache writes
and commit under the incumbent. Exchange full-width inputs to O and down.
The second resource must reproduce the long fused SwiGLU and the short route
returns separate BF16 products for the existing activation. Narrow Metal
wrappers would need explicit guards. Full-width timings do not prove linear
scaling or unchanged reductions after a cut.

* The ideal joined 30% split g=2 needs **1,727.6 MiB** to duplicate the assigned
  packed weights or 6,142.5 MiB for BF16 expansion. The former alone exceeds
  the long AC sample's margin to 12 GiB by 652.5 MiB if the rest is unchanged.
  Even g=1 leaves just 211.3 MiB against that sample. At g=5 the packed copy
  costs 4,318.9 MiB. Original buffer access is essential. Samples cannot bound
  allocator/driver overhead or provide a memory grant.
* If each distinct BF16 boundary array crosses once, g=2 carries **31.73 /
  123.42 GB** per request including historical and current K/V for the assigned
  heads. The largest single input-plus-output join is 73.0 / 72.9 MiB. At
  infinite helper speed it still takes at least 36.59 / 35.77 effective GB/s
  to pay for that traffic within the 30% window. These are logical payload
  bytes, excluding temporary packs, CPU caches, duplicate weight reads and
  actual physical transfers. The copied scenario in the table reoptimizes g.
  No arm may remove the incumbent buffers or shrink the protected reserve.

## Smallest useful falsification

[Prior Accelerate](../../docs/prefill/balance/README.md) splits matched zero
of 120 reference outputs despite exact widened inputs. The same Metal kernel
matched all 120. The old CPU timings are excluded. The public Clang 21
`arm_sme.h` lines 31–35, 61–62, 109–112, 163–164 and 245–246 declare a
streaming feature check, vector length, BF16 and FP32 outer-product updates
and ZA readout. These declarations offer a different **test surface**.
They do not prove CPU, ABI or optional BF16 operation support. Core ML
`MLModelConfiguration.h` lines 17–22 offers CPU plus Neural Engine selection.
`MLMultiArray.h` lines 15–24 exposes no BF16 scalar entry. Neither promises
independent placement or ordered FP32 carry. BNNS exposes BF16 types but
`bnns.h` lines 1784–1821 provide no ordered K16 carry interface.

1. Only after supported runtime feature checks, compare a standalone CPU
   BF16 ZA update with the original K16 GPU helper. Check each FP32 prefix
   before BF16 rounding, including signed zero, tails and cancellation.
   `decision.py` shows exact BF16 inputs whose scalar versus pair rounding
   gives 1 versus 0. That witness describes two possible addition orders.
   It makes no prediction about either processor. Require the FP32-left PV
   operation and exact activation and normalization separately before any
   joint assignment.
2. If that passes, test g=1 on all four real row shapes: gate/up 2,176 each,
   down 640 with full 17,408 inputs. Count useful service through the
   output join, including affine conversion and scratch. Even with free
   offloaded QKV, attention and O, the 3% model permits at most **34.66 /
   36.86 ms** mean for the assigned FFN work per layer-chunk, or at least
   **3.949 / 3.707 TOP/s**. Use full-to-tail multiplicities 3:1 and 15:1.
   A failure here retires that split under these assumptions. Success alone
   establishes no joint gain.
3. Any later test needs actual synchronized overlap with both arm orders,
   no increased peak, active KV byte equality, all 64 IDs and scores, no
   swap-outs and matched complete requests. Stay on stock before mutation
   on any unsupported or unbounded profile. Discard a touched failed turn.

## Offline checks

Run from the research root. Source and evidence pins are transitive through
the three checked helpers. No SDK is required. The optional last command
reads only five public headers for the reviewed toolchain.

~~~sh
D=Research/ProjectHeterogeneous
python3 -I -B -S "$D/decision.py"
python3 -I -B -S "$D/test_decision.py" -v
python3 -I -B -S "$D/test_decision.py" --developer "$DEVELOPER_DIR" -v
~~~
