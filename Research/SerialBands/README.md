# Four serial bands through the 8K residual

**Pending numerical test. Keep the installed reader.** This source-only
prototype asks whether splitting at 512 output rows changes any observable
word between causal attention and the next layer. It has no model loader,
request switch, timer, process launcher, lock handler or publication path.

From this directory with Python 3.10+ in this repository

~~~sh
python3 -I -B -S test_band.py -v
python3 -I -B -S check.py
test "$(python3 -I -B -S stage.py)" = 8d4ab0970682f0fa751aeb975e2df9ef51758e76ee65c86cdac08606d89f2382
~~~

### Portability check

The original staging manifest was `7243fa0f9807aaa88d54fafb5261d379e9a78f04e7d6fa881fd6cf0a46727b84`.
The in-repository wrapper locates the reviewed sources under the repository root.
This changes only the local wrapper digest in the manifest.
Before publication we compared all 8 rendered files byte for byte, including
the build script, and checked every remaining manifest field for equality.
The source identity is `a43abf8cb2112ed6360dd7486ddfe7583d8fdc664e8b3de68f76386a54c4df26`. External inputs still require independent
verification. Neither manifest is a device result.

The eight tests cover CPU geometry, exact source composition and invented
child and supervisor events. They read no kit bytes and run no Swift or Metal.
The manifest hashes the incomplete in-memory stage with the expected hash of
the external header. The missing header prevents compilation at this point.

## Exact question

Use the three noninitial G64 history shapes of the
[short reader](../../Review/scripts/first_read/m5_extended.py).
Past rows and live rows in order are (6144, 2047), (2048, 2048), (4096, 2048).
The [prior short gate](../ShortAttentionGate/README.md)
provides the original synthetic Q, dense K/V, affine4 history and live BF16
overwrite, physical pitch 9728, full causal MLX SDPA, converter control,
candidate head-major kernel, eligibility checks and terminal canary.
Keep qL, kL, Q/K/V and absolute query tile numbers fixed. Offset only stores.

* **U** runs one stock SDPA on the full chunk and uses the byte-verified
  [packed projection wrapper](../../Review/scripts/first_read/m5_more.py)
  for all four products in naxlocal64 mode. Its SHA-256 matches the
  [historical control](../../Review/Research/ProjectDeviceMatrix/probe.py).
* **S** runs the inline shader and the entire downstream graph separately
  on bands 0, 1, 2 and 3 in sequence. Only the last band at start 6144 has
  511 rows. Its BF16 projection wrapper changes the accepted sizes and JIT
  name, leaving the Metal arithmetic and four-tile swizzle unchanged. Each
  band reads its own hidden slice and consumes its own intermediates. Rejoin
  final hidden rows in order. CPU enumeration recovers the same 67,584
  projection tiles per arm and the same tail ownership.
* The [forward order](../../Review/scripts/first_read/M5Unified.swift)
  is context → O → residual → RMSNorm → separate gate and up → compiled
  SwiGLU → down → residual. Fixed-seed normal synthetic matrices scaled by
  1/√K are cast to BF16, then quantized once per role with affine4/G64.
  Both arms share those 165,150,720 packed bytes. Use BF16 hidden inputs
  and scale vector with synthetic epsilon 1e-6. The full primitive calls
  match the reviewed path. This is a reconstructed block with extra
  observation boundaries, without checkpoint, graph optimizer or whole
  reader equivalence. QKV, RoPE, cache append, chunk zero, layer 39 and the
  held final ID are outside this test.

Require finite values and exact unsigned words including zero signs.
The nine boundaries above total 509,524,992 BF16 comparisons across 6,143
rows. Separately compare the 31,452,160 joined hidden words, the attention
canary and the dense K/V conversion. The four further diagnostics per graph
change the projection output parameter to float as in
[control32](../../Review/Research/ProjectPanelLocality/Panel.swift).
Compare 276,779,008 FP32 totals between arms plus every cast back against
the corresponding ordinary BF16 product in **each** arm. These are separate
launches. Intermediate K16 carries and hidden stock SDPA reductions are
unobserved. The prior gate covers selected attention traces only. The CPU
witness 1 and 1 + 2⁻¹² demonstrates why BF16 equality alone misses errors.

Each full and split graph reports fp32_extra in O, gate, up, down order.
For every product require at least one FP32 total that differs bitwise
from its matching BF16 output widened to FP32. Reject counts above the
role's size or a sum across bands different from the full graph. This
detects the degenerate case of reporting widened BF16 for a whole tensor.
It cannot detect isolated widened entries if both arms err identically.
The replay returns the per-role sums across the checked bands. With a
pending outer exit, a preliminary replay passing 1 for outer must return
only the failure “outer guard” and 39 of 39 events before the final check.

## Conditional handoff for one later coordinator decision

Keep short-01 immutable. Stop on any unresolved predecessor, missing proof,
changed dependency or rejection. If separately approved, require the same
verified cutover, frozen revision, shared exclusive supervisor, M5 Pro 48 GiB,
AC, kit and toolchain before and after each phase. Use the trusted
external [short gate](../ShortAttentionGate/README.md) supervisor’s offline replay under independent
registration, terminal and outer exit pins. Only the owner may supply the
callback and read a fresh, authenticated regular copy of
sourcem5fused/M5PackedSource.swift from the original pbench kit.
Its required SHA-256 matches the historical m5extended control and is
af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b.
No regenerated or substitute header is accepted.

~~~python
# In the future reviewed supervisor only, after its input identity checks
s = runpy.run_path(str(D / "stage.py"))
files = s["compose"](stage_pin, short_plan_pin, short_terminal_pin, short_outer_rc,
                     verified_short_replay, read_pbench)
# Check all file hashes against the registered manifest and freshly copied inputs.
# After a separately supervised child and the real outer supervisor exit
c = runpy.run_path(str(D / "check.py"))
result = c["replay"](raw_stdout, stage_pin, stdout_sha256, child_rc, outer_rc)
~~~

The read_pbench(relative_name) callback returns bytes from the authenticated
original pbench root only. The owner verifies both the canonical origin and
the isolated copy. Identical bytes at another root give no provenance.
Do not substitute a LaunchFootprint stage, qwen or project-release kit.
The composition callback is a trust boundary. Bind its code, both parent
pins, full historical kit inventory ced5147b…e64, complete stage, compiler,
three bundles and produced binary independently. The generated build script
retains the pinned 22 objects and Release flags. The private supervisor
would create a new one-use destination, write each file exclusively, build
with bash build.sh KIT_COPY BUNDLE_COPY under the original queue flags,
then execute bench once, no arguments, adding OS_SERIAL_BAND_GATE=1.
Flags alone never authorize a run. The historical MLXFast.rmsNorm API
and FP32 return specialization still require actual compiler validation.

Use a fresh supervisor slot with the same 180 s deadline, process-group
reaping, no swaps, stable AC, free space and sampling coverage as short-01.
Keep process estimates and allocator high-water marks independently below
12 GiB. Retain spent attempts, stderr and partial stdout. Reject any missing
guard, stderr, incomplete stream, unexpected metric, nonzero child or outer
status, changed canary, nonfinite or unequal word. The replay function
checks only the child transcript and supplied exits. Even 39 exact events
grant no launch, speed or reader authority. Any failure leaves stock alone.

## Next stop rule

Only a numerical pass could justify a separate clean cost check. Remove
diagnostic captures and canaries from both timed graphs and recheck outputs
outside the timer. Require a distinct long proof first for the 15 history
shapes, token-major resident inputs, 507/508-row tails, long O mode and
fused gate/up. Use identical inputs and fresh outputs, one warm-up per arm,
then U/S, S/U, S/U, U/S per shape. Charge closures, launch, every affected
operation, joining and device completion. Preserve both order strata and
all attempts. With each shape weighted once per layer, calculate the ratio
of summed per-shape medians S/U − 1 separately by order. Stop if either
order exceeds **2.585% at 8K or 3.589% at 32K**, or on any scratch or
residency regression. Those margins come from the favorable
[conditional model](../BlockCost/README.md), with no timing credit here.
Only a later mixed-grid result saving at least 4.397% / 3.518% against U
in both orders could support a 3% whole-wait hypothesis. Recheck all
predictions, active state, scores, pressure and actual waits before any
request-level conclusion. Never retry a touched cache. The retired CPU
SME path and cross-request state play no role in this experiment.
