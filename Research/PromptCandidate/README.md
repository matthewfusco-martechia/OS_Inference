# One 8K prompt with adjacent attention and projection work

**Hold physical use.** This is a source-only reader candidate for the two seen
AC-02 documents at 8,192 prepared IDs, G64, 64 forced predictions and zero
reuse. No launcher, device grant, timing evidence or change to the 32K reader.
Run both offline checks at the repository root.

~~~sh
python3 -I -B -S Research/PromptCandidate/test_candidate.py -v
python3 -I -B -S Research/PromptCandidate/stage.py | shasum -a 256
~~~

Expected report SHA-256
2f80a099fab42592fc862d3ddd316ae1167eaa12f96c8188311bb4f9c716420b.
The CLI only renders the public structural double. We verified both historical transforms in memory. All 13 generated Swift files passed frontend parsing. We still need to type-check the full target, link it, and verify Metal behavior on the device.

## Optional source handoff

Use [stage.py](stage.py) on an independently verified Performance revision.

1. `compose(repo, original)` takes pre-TimedState m5extended PromptReader
   bytes with digest 9163acb2… and returns eight files plus metadata.
   It verifies ReaderBridge's 0c2d371d… intermediate and the **already
   instrumented** replacement PromptReader, 36,977 bytes at SHA-256
   e7b33e225ead86f24c99cad91d689a260247769f3eb596e287271e37396e16cc.
   Never apply the TimedState reader substitution a second time.
2. `integrate(repo, original, generated)` also checks the unaltered Swift
   mapping from ProjectTimedState.sources(root)[0] before recipes at
   c41b48fc…. The new mapping preserves Command, Oscilla, TimedState,
   M5Packed and M5PackedSource. It contains one command and twelve
   session files under sourceprompt8. The resulting 13-file inventory
   must hash to
   eca250e114fa34d8d6828f3b7a805c33936efd242cbfacc9abeb3d390d155308.
   `verify_final(files)` rechecks it. No inputs are mutated.
3. A future isolated derivative of the m5extended recipe must retain the
   original Release inputs and add OSC_READER_WAVE_DRAFT and
   OSC_READER_BRIDGE_DRAFT on the session module. Only an independently
   authorized comparison build may add OSC_PROMPT_COST. Repeat the detached
   gate on that same binary before compact comparisons. Keep every original
   TimedState environment check and the exact OS_M5_EXTENDED CSV.
   OS_READER_BRIDGE absent or off keeps model.prepare. Full and stride use
   `full` and `stride`. Detached modes are `serial-check` and `mixed-check`.
   Compact `serial` and `mixed` throw without OSC_PROMPT_COST. Refuse unknown
   or unsupported settings. Safe out-of-scope requests can retain the
   independent unchanged reader before mutation. Unsafe allocation requires
   deferral. On any touched failure drain, invalidate and stop. No retry.

## The only changed boundary

Keep chunks 2048, 2048, 2048, 2047, original Q/K/V and RoPE, layer 39,
singleton, native handoff and decode. Substitute only layers 0–38 of the
three history chunks, immediately after their one original cache update.
ChunkKVCache keeps both affine4 G64 histories at pitch 9728, expands the past
and restores the current live BF16 rows. All consumers, including the audit,
share these immutable K/V. Supply Q as [1,m,40,128]. Exchange only the two
Q stride indices and query-length axis in the reviewed short helpers.
The inverse edit must recover the old code. Preserve absolute query offsets,
full key length, head-major K/V, masks and group-uniform barriers.
Request row-contiguous kernel inputs and charge any conversion or copy.

U keeps full-width SDPA and products. S runs four serial bands. M seeds
one attention. Each of 351 mixed grids places the next attention's 320
groups with 4,352 gate/up groups for the preceding 512 normalized rows.
The final O/gate/up/down are standalone on 512 or 511 rows. Join hidden
rows once per block. Keep FP32 K16 order, BF16 stores, original RMSNorm
and compiledSiluProduct. There is no extra synchronization in the compact
graph. Issue order and physical concurrency remain unknown.

Only the wave arms produce M5WAVE8 JSON followed by TIMED_STATE. Counts
describe successful graph requests. Original wrapper counts in gate, up,
down, Q, O, K, V order are [39,39,39,156,39,156,156]. Only Q/K/V record
the 39 original tails. The two band meters use solo attention, O, gate,
up, down, mixed. S expects [468,468,468,468,468,0] and M expects
[117,468,117,117,468,351]. A mixed tail identifies the next 511 query
rows. The original cache advances 160 times before the held token.
No invented M5MORE counter is accepted for either wave arm.

## Rejection gates

* Require complete independently authenticated ShortAttentionGate, SerialBands,
  LongBands, MixedBands, MixedLongBands, GridContract and TimedState predecessors.
  Preserve the ReaderBridge stride and ReaderWave block prerequisites. Recheck
  the new Q interface at every seam including the last ragged tile. Require
  independent device, source, compiler, binary, checkpoint, prompt, slot,
  deadline, cancellation, AC, lock, no-swap and strict sampled peak below
  12 GiB controls. Safe headroom needs separate evidence. A sample is no bound.
  Stop and preserve the first missing word, compiler, guard or peer failure.
* [WaveCheck.swift.in](WaveCheck.swift.in) recomputes U without an append.
  Both compact and tapped outputs must match nine BF16 boundaries and each
  join. Only compact output advances hidden state. Require all 117 producer
  proofs and 490,653,696 live K/V words. Compare 10,794,381,312 FP32 words
  at the final O, gate, up and down accumulators to tapped
  full U, preserving signed zero and checking finiteness, BF16 casts,
  positive FP32-only residual counts for each of 1,872 slices and full sums.
  The tapped path writes FP32 and BF16 in the same dispatch. It cannot
  certify internal registers of compact launches or intermediate K16 carries.
  Stop if that observation is required. Retain memory and failure evidence
  from these costly detached checks. Never count their durations as speed.
* [review.py](review.py) provides `Reviewer(repo).compare(current, trial, arm)`
  on pairs of raw stderr bytes and a list of 64 IDs. It compares geometry,
  cursor-dependent lengths, markers, IDs and both 240-plane post-drain
  roots over 8192 and 8255 rows. Require the absolute AC-02 streams and
  scores separately, including mistakes. Only the dictionary has an older
  pre-decode cache anchor. No natural answer claim follows.
* For an independently authorized follow-up only,
  `Reviewer(repo).budget(anchors, audits, cost)` takes authenticated current
  controls keyed by dictionary and logbook and complete lists of
  (global index, document, arm, pair). AUDIT covers slots 0–9. COST covers
  slots 10–33 in both orders. Original and current are independent
  unchanged TimedState controls. Off uses the derivative binary. Similar
  markers make separate executable authentication essential. The arithmetic
  check requires at least 3% less prepared first-ID time versus current in
  both orders, faster than off, U and S in both, and no document regression
  versus current. Charge all preparation, joins and guard work. Report setup,
  first text, forced end, drain, audit and process costs separately. The
  checker cannot authenticate a process, grant a launch or award timing.

## Why a narrow screen

Review/Research/ProjectRequestSchedule modeled the within-chunk grid.
ProjectDualStream instead paired whole FFNs with other chunks in separate
streams (+0.67% / −0.67% isolated savings). Wider layer-major batching
lost 1.87% / 2.63%. ProjectStaggeredAttention changed only long SDPA.
None of those studies measured this reader.

Research/ReaderWave and ReaderBridge report 8K AC-02 first-ID means of
10.320 s original and 8.255 s current. Transferring the profiled 68.23%
exclusive history share requires a 4.397% cut there to save 247.64 ms
overall. The favorable hot model saves 4.78% of current before extra costs,
leaving only 147 ms for the bridge, 1,053 extra grids, 4.907 GB of logical
join traffic and all other overhead. The dual-stream rate projects 1.38%.
Even independent progress at unchanged durations gives only 9.47%, below
the 12.48% needed for 30% versus original. These are conditional estimates.
Stop if the exposed serial or bridge costs consume the margin. Reaching
60% would also require materially higher throughput across major stages.
