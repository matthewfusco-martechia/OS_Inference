# Conditional 32K serial-band check

**Keep the current reader.** This is an isolated source proposal and an
offline event checker. No checkpoint, actual KV, prompts, private headers,
compiled kernels or measured results are included. It tests numerical
equivalence only. For CPU reproduction from this directory use Python 3.10+
and the [8K predecessor](../SerialBands) in this checkout.

~~~sh
python3 -I -B -S test_long.py -v
python3 -I -B -S check.py
test "$(python3 -I -B -S stage.py)" = 12f13817aec6471836cc9a5ebbc8986b90684e4f633239bff7bca9a2b0179e59
~~~

### Portability check

The original staging manifest was `d8dbe542ee351d9c565b510bffb6061111796e2abd5a7dd36b181fac96df957d`.
The in-repository wrapper locates the 8K stage by its public directory and pins its public wrapper and manifest.
This changes the local wrapper digest and the parent manifest digest in the manifest.
Before publication we compared all 13 rendered files byte for byte, including
the build script, and checked every remaining manifest field for equality.
The source identity is `4f8cf46fc2d46b7ef91564ec1eca2d90b149960129ffc0f744e2bf7ba3b6f7c5`. External inputs still require independent
verification. Neither manifest is a device result.

## What changes

The [holdout plan](../../Review/docs/prefill/metal-core/holdout/plan.json)
pins resident-fused and the seven operator files. The five public operator
inputs include the reconstructed, hash-matched full-width M5Packed wrapper.
The other two are external dependencies. The stage reuses the 8K synthetic
weights, hidden input recipe, comparison protocol and 22-object build
template. It specifically replaces the short head-major path with the long
[resident implementation](../../Review/Research/RegisteredSources/M5AttentionNext.swift).

1. Use all 15 history shapes. Start with (30660, 2043), then chunks 1–14
   with start = chunk × 2044 and width 2044. A single synthetic layer uses
   six contiguous affine4 G64 planes at pitch 33792. K/V each have 16
   UInt32 words and two BF16 scales and biases per head and row. Require
   past-only expansion and original BF16 live rows, with independent
   randomized packed data beyond the seam. Fourteen seams straddle a K32
   slab. Reject short pitch, missing or wrong coefficient plane, incorrect
   lengths, stride, head layout or offset. No cache update is performed.
2. **U** uses M5AttentionNext.run with the original joint converter and
   resident SDPA. Check the entire result against MLX causal SDPA with
   separately dequantized head-major K/V and all live rows overwritten.
   **S** converts once to dense token-major K/V of shape [1,end,8,128],
   strides ending [1024,128,1]. Verify both dense arrays against MLX.
   Run 512, 512, 512 and 507/508 query rows in order. Pass full qL and
   kL and absolute tile ID. Subtract the local origin only in the output
   address. Check the final store canary and rejoin in order.
3. O uses unswizzled **nax64** with 80 columns of tiles. The ordinary
   fused helper computes 544 tiles of 32 gate/up channels. Its original
   BF16 casts, precise sigmoid and multiply supply the active rows.
   Down uses the 80-column **naxlocal64** swizzle. The band wrappers
   preserve all original K16 operations and threadgroup barriers.
   CPU ownership agrees on all 337,920 primary projection groups and
   19,200 attention groups per arm. The isolated block excludes QKV, RoPE,
   chunk zero, layer 39, the held singleton and generation.

## What the witnesses mean

| Check across 30,659 rows | Word comparisons | Scope |
|---|---:|---|
| Converted K/V | 565,123,072 | Both token-major arrays against independent expansion |
| Resident vs stock | 156,974,080 | Full BF16 attention against MLX |
| Live BF16, indices 0,1,2,3,6,7,8 | 1,475,556,352 | Context, O, residual, RMSNorm, fused activation, down, hidden |
| Auxiliary BF16, indices 4,5 | 1,067,423,744 | Separately replayed gate and up after the primary output completed |
| Joined hidden | 156,974,080 | Reassembled BF16 bands against full |
| Projection diagnostics | 1,381,371,904 | Separately evaluated O, gate, up, down FP32 totals |
| Coordinate diagnostics | 397,797,120 | Same resident math, direct vs computed tile coordinate, one head per shape |

Both arms additionally compare the ordinary fused activation bitwise
to compiledSiluProduct of the auxiliary products and to the separate
LongCapture activation. That diagnostic inserts the two
[reviewed stores](../../Review/Research/ProjectPalette/probe.py)
immediately before the fused epilogue. It reads both FP32 accumulators
in their original fragment order. Compare all four FP32 results as raw
words between U and S and every cast back to its ordinary BF16 product.
Reject an entirely widened BF16 tensor in **any** role or band. Each
fp32_extra vector counts FP32 words different from the independently
observed BF16 output widened to FP32. Each count must be positive, at most
the role's size, and the four band counts must sum to the full count.

The coordinate diagnostics compare direct tile 31 against 24 + 7 using
two instrumented copies of the same resident routine. Check the final
59 or 60 rows on head (7 × chunk) mod 40, with complementary encodings,
1,104,640 phase tags, exact FP32 bits and a positive matching count of
nonzero low halves. Both use a compact output and the same token-major
inputs. The actual band store is checked separately through final BF16
words and a canary. Neither diagnostic observes every internal carry
of the uninstrumented launches. Compiler specialization can differ.
The checks exclude a completely widened tensor, not every coincident
rounding error. Synthetic equivalence establishes no model or cache parity.

## Owner handoff, gated on both predecessors

No new supervisor is provided. The owner must first authorize a distinct
single-use slot. Keep the original cutover callback, full identity checks,
lock and AC supervision, 48 GiB M5 Pro, 180-second child limit, no swaps,
storage, coverage, group reaping and both process and MLX peaks below
12 GiB. Reject loss of coverage, unknown exit or nonempty stderr. Preserve
partial evidence and the consumed slot. Do not retry on an existing stage.

The only composition API accepts two tuples of independently retained
(registration SHA, terminal SHA, actual outer exit). Pass trusted replayers
from the supervised short-01 and verified 8K serial-band slots. The latter
must bind the prior short_plan and short_terminal and supply verified,
spent, phase, exit_code, status, reason, interrupt, plan, terminal,
outer_code, samples, sampled_peak, events_sha256, timing, reader_allowed
and the 39-event numerical replay under numerical. See approve_band.
The injected callbacks form a trust boundary. A fabricated dictionary
cannot authenticate actual custody. Keep the stage disabled until that
supervisor exists and independently verifies both registrations.

~~~python
# Inside the approved future supervisor after all identity checks
stage = runpy.run_path(str(D / "stage.py"))
files = stage["compose"](long_stage_sha, short_slot, serial_slot,
                         verify_short, verify_serial, read_pbench)
# After the real supervisor exit and independently authenticated event bytes
check = runpy.run_path(str(D / "check.py"))
result = check["replay"](stdout_bytes, long_stage_sha, stdout_sha, child_rc, outer_rc)
~~~

read_pbench(relative_name) must return authenticated regular copies as
bytes. Only the original pbench root is allowed, with the two relative
names sourcem5fused/M5PackedSource.swift and
sourcem5fused/M5UnifiedFusionSource.swift. Check canonical origin and copy
identity independently before and after use. A hash match at a separate
LaunchFootprint stage, qwen or project-release kit cannot prove provenance.
Both file hashes must match the corresponding sourcem5attnl controls
in stage.py EXT. The packed source SHA starts af309b26, the fused helper
8f8e2ef7. Reconstruct the original helper with the public pinned generator
and verify capture anchors before use. No generated private code is saved
by this module. Require verified matching kit inventory ced5147b…e64,
compiler, modules, bundles, every source and the resulting binary. Use a
new exclusive output directory, generated build.sh with private kit and
Release copies and the original queue flags. The argument-free child
requires OS_LONG_BAND_GATE=1. None of those flags grants authority.

Expect exactly 213 canonical events, no bad counts, all child and outer
guards successful. A preliminary check with pending outer exit represented
by 1 must have only “outer guard” outstanding. The offline replayer checks
the child stream and supplied statuses. It cannot attest to the supervisor.
The dry stage has not validated actual Swift API compatibility, helper
materialization, memory, time, numerical agreement or device execution.
Any failure stops here. Even a match could justify only a later clean
[split-cost comparison](../SerialBands/README.md) with separate thresholds
by order. No timing, admission or whole-reader result is earned here.
