# A fragment layout for complete historical K/V slabs

This is a single synthetic screen on the 48 GiB M5 Pro. It cannot promote
a model change. The question is whether storing each lane's eight BF16
inputs together repays the extra scatter in the existing converter. The
control is the byte-identical m5attnl resident bridge and kernel. The
candidate changes the transient expanded arrays and their matching loads
only. Neither path writes the physical affine4 cache.

## Reproduce offline

```sh
F="$PWD/Research/ProjectHistoryFragments"
python3 -I -B -S "$F/mapping.py"
python3 -I -B -S "$F/test_fragments.py"
# Optionally regenerate and inspect the six Swift sources in memory.
python3 -I -B -S "$F/test_fragments.py" --parent "$PBENCH/sourcem5attnl"
```

The proof uses only the Python standard library and the pinned
ProjectAttentionBudget/report.json. Driver and tests also use
ProjectAdjacent/{adjacent.py,sources.py,journal.json} and the three
scripts/first_read inputs in journal.json. No private source, SDK or model
is needed to replay. The optional test and actual staging require the
two pinned private control Swift files. The stage never writes to them.
The generator uses the reviewed adjacent harness for the existing
selection guards, synthetic inputs, timing and build checks. It includes
no shared-slab adjacent kernel in the new build.

## Physical procedure

Only the queue owner should run these steps under the existing exclusive
device lock, on AC. Keep F absolute. Point OUT at a fresh absent private
directory. Use the original pbench with its lib objects, Swift modules,
header trees and sibling qwen Release bundles. The build verifies the six
Swift input hashes and all 22 linked objects before compiling. Header,
SDK and resource identities are environmental assumptions.

```sh
set -euo pipefail
cd "$PBENCH"
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1
STAGE=$(python3 -I -B -S "$F/fragments.py" stage .)
test "$STAGE" = c48e98517c1b68d3d147d87235d712972aa4732d340378c154f7ca863c1eda07
bash fragmentsprobe/build.sh
PIN=$(python3 -I -B -S "$F/fragments.py" register . "$OUT")
printf '%s\n' "$PIN"
python3 -I -B -S "$F/fragments.py" run . "$OUT" --pin "$PIN"
# Record the printed evidence_sha256 independently as SHA.
python3 -I -B -S "$F/fragments.py" replay "$OUT" --pin "$PIN" --evidence "$SHA"
```

The driver digest is
`1786eb2df2811b9c469ee6cd136aa00037e4dc933b51767229888e1f1b30a203`.
Source identity
`d85e276ff70541fe3909e480be66485e3bf0041a895c967e07c815d8225f0e97`
binds both kernels and the independent inverse before bench generation.
The separate stage digest covers the benchmark, build script and source
inventory too. Registration binds the executable, current driver, shapes,
checks and gates. Replay consumes precisely plan.json, samples.jsonl and
clock.json under OUT/records. A partial or reused run fails closed. Preserve
incomplete evidence on a guard failure. The process timeout is 360 seconds.

## What is checked

For each group of 32 old rows, each head has 16 fragments of 32 lanes
holding eight BF16 words per lane. The old loader fetches four adjacent
channels from each of two rows eight apart. The new converter stores each
four-word half directly to the corresponding lane. The key order is
16-channel segment followed by row half. The value order is segment
pair, row half, then segment parity. Each orientation follows the
original K or V loop nest. The consumer reads one aligned vector per lane
straight into each fragment. The same QK transposition flags, ordered
MMA calls, softmax, barriers and normalization remain.

The integer proof visits every one of 32,768 addresses per plane and
compares producer offsets with an inverse derived from native lane
coordinates. It checks alignment relative to a 16-byte base and the slab
pitch. Every 64-query block can see all floor(start/32) complete past
slabs. The remaining visible loop keeps stock addressing, as does the
masked edge. That includes the partial history/live seam and the final
partial slab. All eight seam residues occur in the 18 cases. The raw
candidate is exercised for 8K but the selector rejects it. All three
short controls must take the ordinary MLX fallback and match exactly.

Before timing each shape, the host checks the actual physical cache pitches
and query channel stride. It checks four evaluated no-copy BF16 buffer
addresses for 16-byte alignment and dense pitches. An independent Swift
inverse compares each physical candidate word with its ordinary converter
word, including all unmodified suffix words. The ordinary result must
also match finite MLX dequantization with the live BF16 rows restored.
Total coverage is 602,869,760 words, including 527,040,512 rearranged
words. Each warmup and timed output must agree with the causal MLX BF16
oracle, which covers 188,426,240 outputs per pass. The alignment check
is on the audit allocations. As with the original vector stores, timed
allocations rely on MLX alignment. No extra synchronization is added to
read those addresses in a timed dispatch.

## Advance or stop

Eight paired rounds per shape use AB, BA, BA, AB, BA, AB, AB, BA. A is
resident, B is fragments. Host time includes conversion, attention,
dispatch and completion. Input preparation and checks are outside this
interval. Each of the 15 long shapes contributes its median once. Require
at least 10% saving on that sum, and a positive saving on the separate
sums of medians within **each** order. Require exact finite results on
all 18 shapes, the full inverse, guard and bypass checks, original clock
and AC checks and zero swap-outs. A valid negative report can exit zero.
Only advance_to_first_reads can justify a separate whole-prompt experiment.
MLX peak active allocation growth does not measure process footprint.

For 39 layers, 40 query heads and 32 query blocks, 382,287,360 of
407,693,520 long slab visits can take this layout. Across 128 lanes and
32 fragments per lane this changes 3,131,698,053,120 logical four-word
reads to 1,565,849,026,560 eight-word reads. The payload remains
25,053,584,424,960 logical bytes. No hardware count or DRAM saving is
inferred. Code generation can already combine accesses, and conversion
now scatters two stores in place of each original full-slab store.

The prior exclusive combined interval was 15.905 s in a 44.965 s profile.
Scaling its share to the 45.091 s matched AC control gives 15.949 s.
A proportional 10% cut there would save about 1.595 s, leaving roughly
43.50 s. The 30% target against 54.256 s would require a 44.6% cut in
this interval alone. The 60% target would require 146.6%. These are
sensitivities. No prompt improvement is established by this probe.
Any later integration must retain the unmodified fallback until the
physical cache layout, live rows, device, schedule and allocation ABI are
established and all forced IDs, active cache words and memory tests pass.

## Measured decision

**Retire this layout.** The [M5 report](../../docs/prefill/project-cycle2/evidence/fragments-01/verified.json) includes 144 paired rounds. No round favored the candidate. The sum of medians for the 15 long shapes rose from 401.25 to 523.94 ms. The penalty was 30.70% with the control first and 30.40% with the candidate first. All three 8K shapes also regressed, by 18.80% in aggregate.

The inverse conversion reproduced 602,869,760 BF16 words, and each method passed the 188,426,240-word output check. Peak active allocation growth was identical across the methods at each length. The clock includes conversion, so these data cannot isolate the cost of the extra stores or attribute a hardware stall. Keep the original reader.
