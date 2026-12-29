# Can a full-width projection pipeline hide the next chunk's attention?

**Retain the current readers.** First establish a real gain in the earlier
8K mixed-block test. This follow-on has a plausible use only if the device
can actually sustain concurrent attention and projection work, and the
main measured loss is the cost of splitting the projections. Moving chunk
boundaries cannot remove exact causal work. Even full overlap of every
history-attention call would miss 60% at both lengths.

### Reproduce offline

Run these checks in this directory using Python 3.10 or later. The program reads 17 public summaries and code files
listed in [decision.py](decision.py). It never reads individual traces,
documents, live receipts, models or machine state. It has no launch API.

~~~sh
python3 -I -B -S test_decision.py -v
python3 -I -B -S decision.py | shasum -a 256
python3 -I -B -S decision.py
~~~

Expected report SHA-256 is
fa9e739e62d5afb91de0d64370bbc1d65193cb7242eaea453d727919ceb8840d.
Use --repo PATH to select another identical source checkout. Aggregates
are compared by byte digest. Semantic checks also rejoin the control
identity, all four paired observations per arm, command counts, interval
unions and useful operation counts. The upstream checks own raw validation.

### Observed controls

These are [AC-02](../../Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json)
G64 first reads with prepared IDs, loaded model, zero reuse, 64 forced
predictions, 1,024 matching IDs total and four detached cache audits.
All four observations per arm enter every mean. The [published endpoints](../../Review/Research/ProjectCorrectLatency/README.md)
are rounded, with first text inside the same interval. The clocks exclude
load and exit. No natural completion time can be inferred.

| Original → current, seconds | 8,192 | 32,704 |
|---|---:|---:|
| First ID | 10.320474 → 8.254597 | 54.255506 → 45.091262 |
| First text | 10.320536 → 8.254654 | 54.255570 → 45.091322 |
| ID 64 | 12.676 → 10.481 | 57.258 → 47.977 |
| Correct / wrong at stop / capped per arm | 2 / 2 / 0 | 0 / 2 / 2 |
| Distinct correct fields per arm | 15/16 | 4/16 |

### What must change

The two percentages use the original first ID. The additional 3% screen
uses current. The separate 8K and 32K instrumented dictionary sessions
took 8.647 and 44.965 s, roughly +3.0% and −4.3% vs their own controls.
Transfer the [bulk union](../../Review/Research/ProjectAmdahl/report.json)
as a fraction of each instrumented wait. For charged estimates preserve
every second outside the exclusive combined projection and attention
interval. Count two useful operations per multiply-add over n−1 rows and
39 full layers, including the diagonal once. Timings can include stalls,
softmax or activation. No physical bandwidth or peak rate is established.

| Conditional requirement | 8,192 | 32,704 |
|---|---:|---:|
| Further seconds to cut for 30% / 60% | 1.030 / 4.126 | 7.112 / 23.389 |
| First ID needed for 60%, s | 4.128 | 21.702 |
| ID 64 if only that first-ID change occurred, s | 6.355 | 24.588 |
| All history attention free, maximum saving, s | 0.994 | 16.026 |
| Remaining gap to 60% in that case, s | 3.133 | 7.363 |
| All expansion free, maximum saving, s | 0.055 | 0.273 |
| Remove everything outside the matrix command union, s | 0.413 | 1.288 |
| Minimum FFN-only service multiplier for 60% | 3.80× | impossible |
| Combined useful TOP/s for 60%, everything else free | 57.61 | 58.50 |
| Combined useful TOP/s for 60%, charged remainder | 65.70 | 65.16 |
| Projection TOP/s even with free attention, charged remainder | 58.30 | 43.24 |

Each maximum holds its unaffected work fixed. **Do not add maxima.**
Even deleting gate, up, activation and down entirely at 32K can save
at most 22.436 s at those durations. At the most favorable observed
[per-class arithmetic rates](../../Review/Research/ProjectArithmeticRates/report.json),
one shared resource would take 7.373 / 39.275 s with everything else free.
Keeping the remainder raises these to 7.881 / 41.492 s. The 60% target
requires cutting that helper service itself by 50.90% / 50.39%.
This is the discriminator for a larger architecture. Require a real
ordered FP32 primitive or independent exact service delivering those
throughputs including packing and completion before investing in that
goal. The [SME experiment](../../Review/docs/prefill/project-cycle2/evidence/parity-01/verified.json)
disagreed on 448 of 512 words on its first cancellation panel.

### Exact boundaries

For query q in a chunk starting at s, keys below s use re-expanded G64
K/V. Keys from s through q use the original live BF16 values. A changed
start t changes the precision source of exactly |s−t| valid pairs for
that query. These counts refer to affected operands, not measured unequal
values. A two-key equal-score fixture in [test_decision.py](test_decision.py)
changes output BF16 3f20 to 3f00 after one operand rounds.

| Affected causal positions per head and layer | 8,192 | 32,704 |
|---|---:|---:|
| All valid query/key pairs | 33,550,336 | 534,759,456 |
| Split each original logical chunk into up to 512 live rows | 6,289,920 | 25,065,984 |
| Merge each adjacent pair with one live boundary | 8,386,560 | 33,421,444 |
| Merge everything or drop history | 25,159,680 | 501,321,660 |

Splitting only query ownership with unchanged absolute rows preserves all
valid work. The issued 64×32 geometry spends just 0.79% / 0.49% of its
slots on padding and masked edges in this model. Those are counts, not
seconds. Keep the exact six-plane append, masks, current precision, head
mapping, K16 accumulation, ordered K32 softmax and BF16 casts.

### Conditional next design

The earlier [reader](../../Research/ReaderWave/Layer.swift.in)
splits projections and pairs one band's gate/up with the next band's
attention. [Dual-stream](../../Review/Research/ProjectDualStream/README.md)
used separate MLX streams after O, with a two-chunk pair. This design
would instead mix **full-width** O, gate/up and down with three consecutive
portions of the next chunk's attention in three successive grids.

* Freeze four original chunks per window at both lengths. At each layer
  start with the first chunk's normal QKV, append and attention. For
  each successor j, form its normal QKV, RoPE, append and conversion once,
  only after j−1's last attention read. All chunks have their own layer
  input. Work at the original offsets and pitches 9728 / 33792.
* Alongside j−1's O, gate/up and down respectively, issue the attention of
  j at query rows [0,192), [192,1408), [1408,m). These boundaries divide
  32 tiles into 3/19/10 by rounded matrix work. Keep Q length and every K/V
  source, mask and absolute query index unchanged. The last attention band
  owns the ragged tail. All mixed projection inputs are full 2048 or 2044
  rows. Each group does only one job. Respect original residual, norm,
  separate short or fused long activation and stage dependencies. Join
  j's attention, finish the window's final post-attention path alone,
  then advance a layer. Preserve layer 39, singleton and decode.
* The [8K](../../Research/MixedBands/Body.metal.in) and
  [32K](../../Research/MixedLongBands/Exchange.swift.in)
  operators accept different hard-coded job maps. Neither can run the
  proposed mapping. A successor needs its own checked owner map, disjoint
  stride and lifetime proof, no extra KV writes and group-uniform barriers.
  Additional buffer stress for four chunks is 132 / 228 MiB, charging
  three extra hidden states, two contexts and one late dense K/V pair.
  Sampled peaks cannot establish any live 12 GiB guarantee.

### Price and stop

Lower aggregate charge uses exclusive historical attention H and exclusive
projections minus all QKV. Upper uses the history union and sum of O,
gate/up and down durations capped by the joint union less H. Scale to AC
once. Divide H by causal pairs and projection cost by measured stage
proportions and rows. These allocations are assumptions, not per-wave
measurements or confidence limits. For each concurrent pair of durations
A and P, preserving each one's cost bounds credit by min(A,P). A single
shared service at throughput R must spend at least
max(A, P, (attention work + projection work)/R). Solve this piecewise sum
directly. The free-overlap ceiling follows from the two branches even
if throughput is unbounded. The helper sensitivity prices each class
separately on one resource. Keep every join and residual charge visible.

| Four-chunk window, lower charge | 8,192 | 32,704 |
|---|---:|---:|
| Mixed grids / selected seconds | 351 / 5.428 | 1,404 / 30.522 |
| Ideal independent saving, s | 0.993 | 11.688 |
| Modeled whole saving at prior dual rate | −3.19% | −5.20% |
| Modeled whole saving at per-class helper rates | 3.43% | 5.78% |
| Above 3% at those rates, before added costs | 35.65 ms | 1,254.81 ms |
| With one exposed join at 200 GB/s and 50 µs per grid | 2.92% | 5.41% |
| Required changed-block reduction for 3% whole | 4.563% | 4.432% |
| Minimum effective TOP/s for 3% with that extra cost | 32.28 | 31.10 |

Both proxy cases borrow unrelated operator rates. The stress case prices
a read and write of every joined BF16 attention element. Actual exposed
traffic and synchronization are unknown. The 8K deficit to 30% even
with all history hidden is just 37 ms, smaller than the diagnostic
perturbation. None of these scenarios proves a device limit.

**No new run on this evidence.** If the prior mixed grid wins against
serial in both orders but splitting the FFN consumes the gain, first test
one full four-chunk layer at 8K. Require exact outputs against the
unchanged reader and a serial same-map control, including all BF16
boundaries, tapped FP32 words and separate compact outputs. Include
append, conversion, setup, lifetime, rejoin and completion. For a timer
covering more than the selected work, recompute coverage or charge its
absolute delta once. Require at least 3% projected whole gain after all
costs in both orders before testing 32K and the original fresh panel.
Require all 64 IDs, all 240 active planes after prompt and generation,
all original scores including errors, protected reserve, cancellation,
no swap and peak strictly below 12 GiB. Unsupported work retains stock
before mutation. Discard touched state on failure. No use of a separate
cache profile or claim of correct-answer acceleration.
