# Two chunks through two layers

**Offline apparatus only.** Require independently accepted [order](../RelayOrder/README.md) and [seven-role](../RelayRoles/README.md) receipts before an exclusive supervised comparison. Preserve every earlier refusal. No device ran for this change. Neither overlap nor a gain is established.

Can the unchanged compact [RelayPanel](../RelayPanel/relay.metal) plus the [two-chunk schedule](../LayerRelay/README.md) beat the original staged projections with the same causal attention? Freeze four fresh service windows in control, relay, relay, control order. Require exact results before advancing and a strict decrease in total elapsed nanoseconds in each pair. A win would apply to this combined schedule and kernel change. It would not isolate the contribution of either.

## Scope and provenance

* Two independent synthetic layers share each layer's own immutable weights across chunks. All 28 projection calls per window have 2048 rows and the seven original Qwen3-14B widths. The fixture extends [the role inputs](../RelayRoles/fixture.hpp) to two layer seeds. Every arm starts from both fresh source arrays. No model, private documents, prefix reuse, alternative sequence lengths or session cache.
* The generator checks the original private packed header af309b26… and extracts the staged 64-column helper. Query uses the plain 18 KiB double bank. The other six roles use vector loading with the four-row locality permutation, following the [short route](../../Review/scripts/first_read/M5Unified.swift) and [shape expansion](../../Review/scripts/first_read/m5_more.py). Two unused batch offset routines require absent MLX utilities and are omitted. All weight decoding remains inside the dispatch. Relay uses the exact private witness library's relay_panel with audit disabled, 32 columns and the bound poisoned witness buffer. Both paths keep gate and up separate.
* Both arms run the [registered resident attention](../../Review/Research/RegisteredSources/M5AttentionNextSource.swift) with 40 query heads, 8 KV heads, head size 128, scale 1/√128, causal offsets 0 and 2048 and real online softmax and PV. The standalone preamble supplies the missing float finite minimum. The same resident implementation serves both chunks, including the first. This differs from a reader that dispatches stock attention on the first chunk.
* [Shared plumbing](bridge.metal) applies synthetic unit-weight RMS, per-head RMS, nontraditional RoPE with synthetic frequencies, two residual updates and the standalone role activation on both paths. Each chunk packs G64 K and V once using the [native affine rule](../../Sources/OscillaEngine/Metal/LongContext.hpp) with contiguous per-chunk storage. Dense conversion reads BF16 live data and expands only the earlier chunk. This differs from MLX strides, trained normalization weights, full capacity reservations and YaRN scaling. The same activation library and attention serve both arms, so equality does not independently validate their math.
* Label a node 2×layer + chunk. Control executes complete nodes 0, 2, 1, 3 on one queue. Relay submits QKV for both chunks before the first post-attention work. Each earlier chunk immediately submits its next layer QKV after down and residual. Metal events connect the projection and attention queues on every QKV release and context return. The attention queue is chronological within each layer. Every node has distinct scratch and packed state.
* All 132 guarded buffers total 2,604,075,264 requested bytes. A separate allocation enumeration caught an initial omission of 25,165,824 dense bytes. The 3 GiB buffer budget excludes counters, command buffers, library, driver and allocator overhead. Retain independent process peak sampling, strict 12 GiB cap, reserve and all existing load and no-swap guards. Full intermediate retention is diagnostic memory.

## Clock and checks

Warm setup outside the clock includes standalone library loading, pipeline creation, synthetic packed checkpoint construction, persistent arena allocation, poison fill and counter storage. The start precedes both input copies and event allocation. Prepared precedes graph encoding. Submitted follows all twelve command commits. Synchronized follows the final post command. Drained follows all completion and status checks and the second paired timestamp. Charge CPU submission, actual unpack, normalization, activation, data dependencies, attention, event handoffs and drain. Everything uses shared memory, with no hidden CPU expansion. The host resolves counters and audits after drain, before the next arm. It digests all immutable arrays and every output buffer in fixed order, including 84 node planes and both copied inputs, and rejects changed guards, nonfinite or empty BF16 planes and any digest divergence. Compact launch internals remain unobserved. Prior role receipts cover only the registered intermediate stripes.

Every window emits 68 pairs of Metal compute-stage counter samples to stderr, one encoder per dispatch. Indices are node×17 plus the operation index in [FIELDS](review.py). Separate sample buffers collect the 48 projection-side and 20 attention-side encoders. A paired CPU/GPU reading at each end bounds GPU samples. Refuse unsupported counters, failed resolution, missing or repeated labels, invalid clocks or violated dependencies. Preserve a failed trace. No fallback to CPU timing or command buffer envelopes for overlap.

For each window the reviewer intersects the union of the 28 projection pass intervals with the union of the four causal attention pass intervals. No auxiliary stages enter this intersection. The ratio uses GPU ticks throughout. Per-role intersections can overlap each other. The reviewer also compares each relay ratio with its paired control. Stage windows include stalls, time sharing, scheduling and synchronization. A positive intersection is evidence of overlapping GPU pass lifetimes only. These counters cannot prove simultaneous arithmetic issue. Reject any conclusion about physical occupancy, device bandwidth or a separate accelerator. Do not infer gains at other widths, on whole documents or toward the 30% and 60% goals.

## Reproduce offline

Use an empty private OUT directory, the registered M5PackedSource.swift as PACK and the mounted Metal compiler directory BIN. Never publish generated sources, libraries or raw traces. The initial standalone builds exposed the absent batch utility and finite limit described above. The corrected sources compiled and linked, with an unused QUAD_SIZE warning in each packed header. The host built with warnings as errors. Five Python tests passed, including simulated divergence, missing samples, duplicate clocks, broken dependencies, altered drain, incomplete receipts, buffer sizes and swizzle coverage.

~~~sh
set -e
export TMPDIR="$OUT" CLANG_MODULE_CACHE_PATH="$OUT/modules"
mkdir -p "$OUT/modules"
python3 -I -B -S test_service.py -v
python3 -I -B -S emit.py "$PACK" "$OUT"
for k in staged local attention; do
  "$BIN/metal" -std=metal4.0 -fno-fast-math -fmodules-cache-path="$OUT/modules" -c "$OUT/$k.metal" -o "$OUT/$k.air"
done
"$BIN/metal" -std=metal4.0 -fno-fast-math -fmodules-cache-path="$OUT/modules" -c bridge.metal -o "$OUT/bridge.air"
"$BIN/metallib" "$OUT/staged.air" "$OUT/local.air" "$OUT/attention.air" "$OUT/bridge.air" -o "$OUT/service.metallib"
xcrun clang++ -O2 -std=c++20 -fobjc-arc -Wall -Wextra -Werror -framework Foundation -framework Metal service.mm -o "$OUT/service"
~~~

## Supervised contract

The existing exclusive supervisor owns eligibility and execution. Enroll the source tree, device, fixture, executable, unchanged witness library, role activation library and fresh service library. Require prior accepted receipts, independent quiet checks, AC and the original runtime guards. Pass the last three libraries in that order, then --barrier. Capture stderr privately as an exclusive binary stream. Sample startup at R before G, poll continuously, sample after the single stdout summary and send E. Require a timely zero exit, contained cleanup and independent review. A claimed slot is spent even on failure.

Call review.review with the raw stderr bytes, parsed summary, independently verified trace SHA-256, workload pin, supervisor peak in bytes and independently verified checks from the [paired scorer](../RelayWitness/mixed.py). Its coefficient and K16 flags refer only to the preceding bounded witnesses. Never infer them from output hashes. This pure offline calculation does not authenticate a receipt, authorize dispatch or rank an engine. A mismatch, untrusted observation, one-order loss, missing counters or unverified predecessor keeps the standard engine and MLX fallback unchanged.
