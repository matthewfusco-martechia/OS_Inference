# Full-width control before an 8K band experiment

**Hold physical work.** This draft isolates the cost and numerical risk of taking
ownership of the 8,191 multi-row tokens from model.prepare. It contains no
band attention, mixed dispatch, benchmark entry point or launch permission.
Only CPU source and synthetic metadata checks were run.

Run these checks in this directory with Python 3.10 or newer.

~~~sh
python3 -I -B -S test_bridge.py -v
python3 -I -B -S stage.py | shasum -a 256
python3 -I -B -S review.py | shasum -a 256
~~~

Expected report SHA-256 values are
f06435a7295d1e55cd5dc0e86243433111dc86a7d4c42ccdfae6db60462a47f5
and dd3491e1fa83047d2b3766f8bb4ef7bb68a8d0ea2858bf9c46d1853f5fb525a3.

## Source contract

[stage.py](stage.py) reads the frozen [ReaderWave](../ReaderWave/source.py)
and pinned Performance sources. Public composition uses the reviewed
PromptReader as a structural double. The historical reader has a different
signature and constructs LMInput and balanced PrefillParameters inline.
The coordinator independently verified this in-memory historical transform
against the authenticated original m5extended source. The public dry command
checks only the structural double and reports checked_historical=false.

In a future isolated derivation of Review/Research/ProjectTimedState, retain
its control sources and validation. After verifying the complete source
inventory and before applying its reader() substitution, call
historical(repo, original_bytes) on the m5extended PromptReader only.
That returns the **already TimedState-instrumented** replacement bytes.
It requires input SHA-256
9163acb2bc7e8436d65c73c7c74300dd36fe7a626c32bc92a6f53fb799efb142
and output 31,937 bytes with SHA-256
0c2d371d985f25da9f67689f49475e876b1271bbbc719e6cb8811447d494381f.
Preserve the original Command, Oscilla, M5Packed, M5PackedSource, TimedRequest
and binaries separately. Any new program needs separate registration,
compiler and binary receipts, model and exact two-document authorization,
host, lock, power, no-swap, sampled peak below 12 GiB and process checks.

* Require the future Swift define OSC_READER_BRIDGE_DRAFT and retain all
  TimedState flags including OS_TIMED_STATE=1 and the registered
  OS_M5_EXTENDED. OS_READER_BRIDGE absent or off keeps model.prepare.
  Explicit full and stride are isolated alternatives. Invalid or unsupported
  explicit requests throw. Never replay a touched request or switch arms.
* [Bridge.swift.in](Bridge.swift.in) reuses the RMSNorm objects, embedding,
  actual registered YaRN and seven installed QuantizedLinear wrappers per
  layer. The m5_extended.py installation and dispatch source is byte unchanged.
  Every wrapper must reference the same schedule and the right layer, role,
  input width and mode. Q uses nax64. Gate, up, down, O, K and V use
  naxlocal64. The 273 slots must each advance once per chunk. Layer 39
  retains unwrapped K/V. Each layer writes once at the original seam.
* Keep the chunks 2,048, 2,048, 2,048 and 2,047. ChunkKVCache.update owns
  the G64 write, history expansion and current BF16 overwrite. Full causal
  MLX SDPA, O, residual, post norm, separate gate/up, compiledSiluProduct,
  down and residual remain in order. Verify 40 cursors at 8,191 before
  returning the one held token. The original schedule.finish resets the
  wrappers before the untouched singleton, first prediction, cache handoff
  and C++ decode. Model preparation and this explicit graph may schedule
  different temporary allocations. Charge the difference.

## First rejection

1. Only after independent predecessor, grant and safety review, use the
   already seen AC-02 dictionary at 8,192, freshly loaded with zero reuse.
   Require a successful original TimedState ref/current pair. In fresh
   processes compare off, full, then stride against that current control.
   Stop on the first refusal. Repeat for the seen logbook only after success.
   Preserve every adverse receipt. The unchanged parent policy still governs
   prompt identity, clocks, scorer and safety. Exact matching also preserves
   any incorrect answers.
2. Preserve the raw stderr bytes. The M5MORE line ends with 1092 273. The
   optional second line is BRIDGE8 full 160 156 117 0 0 or
   BRIDGE8 stride 160 156 117 117 490653696. Fields after the mode count
   bulk appends, SDPA calls, history blocks, layout proofs and BF16 live K/V
   words checked. The marker is emitted after the drain and both state hashes.
   The last line remains TIMED_STATE. The original two-line verifier must
   continue rejecting extra lines. A separate future collector should
   authenticate the new stream and invoke review.compare(reference, trial,
   mode) on pairs of (raw_stderr_bytes, list_of_64_IDs) as an additional
   check. This compares exact IDs, digest and fixed geometry, including the
   post-drain prompt digest and all 8,255 active rows excluding padding.
   It cannot authenticate a process or an archival anchor by itself.
3. Stride explicitly evaluates history producers. Require full Q and SDPA
   heads at trailing strides [128,5120,1], two dense K/V at [end×128,128,1],
   hidden and post at [5120,1], and all 12 O/gate/up/down packed planes
   dense at actual K/8 and K/64. All 18 simultaneous spans must be aligned,
   disjoint and exact in byte count. Four post views must alias their parent
   in order with no gaps or copies, including the last 511 rows. Compare every
   current K/V word after the overwrite as UInt16, including signed zero.
   Failure forbids mixed integration. Materialized evidence alone cannot
   establish lazy view layout, prove FP32 carries or grant timing credit.
   The future operator still needs a guaranteed runtime input contract
   or a charged guard, plus the separate live FP32 and BF16 gates.

## Architectural limit

The measured AC-02 original/current first-ID means are 10.320/8.255 s and
54.256/45.091 s. All other figures below are conditional. [review.py](review.py)
replays the public BlockCost and ProjectSpeedFrontier inputs used by
[ReaderWave](../ReaderWave/budget.py). With L = n − 1, the unchanged 39
bulk layers do 39 × (2 × 5120 × 64512 × L + 2 × 5120 × L × (L+1)) useful
projection and causal QK/PV operations, counting two per multiply-add.
These omit masking waste, final layer, normalization, expansion and decode.

| Quantity | 8,192 | 32,704 |
|---|---:|---:|
| Useful trillion operations | 237.83 | 1,269.67 |
| Effective TOP/s at separate hot helper rates | 32.26 | 32.33 |
| Required for 30% off original with all other work free | 32.92 | 33.43 |
| Required with transferred unmodified time retained | 34.91–35.41 | 34.60–35.50 |
| Required for 30% off current with all other work free | 41.16 | 40.23 |
| Required for 60% off original with all other work free | 57.61 | 58.50 |

The ranges retain the time outside the five command classes, transferring
inclusive and exclusive shares of a separate instrumented profile. The
class-hot repeated-panel rates are empirical proxies. No silicon upper bound
or observed reader acceleration follows. The two branches share GPU matrix
resources. A band still needs its attention before O and post norm, and its
own activation before down. Even giving this four-band schedule completely
independent lanes at unchanged branch durations and all raw overlap credit
yields only 9.47% / 19.29% off current. At 8K that misses the 12.48% cut
needed for 30% versus original. The favorable hot scenario is 4.78% / 6.14%.
For a 3% follow-up this leaves only 147 / 1,415 ms for **all** extra
bridge, split, join and guard costs. If the 8K bridge alone consumes that
margin in counterbalanced comparisons, stop this rationale before a grid.
The cheap parity checks themselves provide no such timing evidence.
