# Can the M5 skip exact SwiGLU products?

**Stop before changing the arithmetic.** Dropping small values is unsafe. Skipping an entire zero product fragment has a defensible conditional proof, but the published profiles give no occupancy counts. At 32K, even a perfect down skip with 5% of the old down time spent on checking would miss the 30% first-read target.

## Why a magnitude cutoff fails

The [affine loader](../../scripts/first_read/m5_packed_source.py) decodes each weight before the ordered K16 updates. The [fused epilogue](../../scripts/first_read/m5_unified_fusion_source.py) rounds gate, up, sigmoid, SiLU and the product to BF16. A negative gate is no certificate. Under this rounding model, gate −16 and up 2¹⁹ yield −0.9453125.

For the exact witnesses use gate 16, for which the sigmoid rounds to 1. Only channels 0, 64 and 128 of the 17,408-channel input to down are nonzero. The first and last contribute +1 and −1. Each occupied K16 update contains one nonzero term. A legal affine4 group for coefficient x uses scale −x, bias 15x, code 14 at the selected coordinate, and codes 0 and 15 at inactive coordinates. A single unit input among the 5,120 channels produces each required gate and up value. This is a local arithmetic fixture, with no claim about actual checkpoint frequencies.

| Middle up | Down weight | FP32 after middle | Final BF16, kept / dropped |
|---|---:|---|---|
| 2⁻²⁴ | 1 | 3f800008 | 3580 / 0000 |
| 2⁻³⁰ | −3 | 3f7fffff | b380 / 0000 |
| 2⁻⁴⁰ | 1 | 3f800000 | 0000 / 0000 |

The first contribution is invisible to a BF16 check at 1. The second is smaller than half the *upward* FP32 spacing there. Its negative sign crosses the closer downward midpoint. Later cancellation exposes both errors.

For a conservative conditional certificate take A and W as absolute maxima over the whole K16 update and e as the smallest binary exponent of the **normal** FP32 accumulators. Require 32AW < 2^(e−25). Under an IEEE binary32 nearest-even addition tree with normal products and intermediates or exact zeros, the right side lower-bounds the closest half gap. Every subtree away from an accumulator contains at most 16 products. Its magnitude is at most 16AW × (1+2⁻²⁴)¹⁶, less than 32AW for positive A and W. Each addition on the accumulator path therefore rounds back to the same word. Reject zero, subnormal and nonfinite accumulators for this test. At unit magnitude the sufficient condition is AW < 2⁻³⁰. This argument assumes binary32 tree behavior. [Earlier reductions](../ProjectVectorOrder/README.md) did not reproduce the hardware's mixed-exponent digest, so the model alone cannot certify a Metal instruction.

## Exact zero-support guard

For each 16-row activated fragment, set bit k if any row has a nonzero BF16 magnitude in channel k. For each 32-column weight fragment, make the same mask from the **decoded BF16** coefficients. Reject nonfinite inputs. The intersection is empty exactly when every scalar product of this 16×32×16 update has at least one zero operand. This includes disjoint supports where both fragments contain nonzero words.

If all 512 prior accumulator words are normal or +0, adding only signed zeros preserves them under nearest-even arithmetic. Reject −0 since adding +0 could change its sign. A real implementation must check the actual device semantics before relying on this rule. Keep every other K16 step in order. Guard a whole SIMD group uniformly, preserve the four groups' shared weight staging and barriers, and use the original operation on any uncertified case. Even a safe arithmetic skip need not save the shared unpack. The 32K producer fuses gate and up before the activation exists. No producer credit is taken at either length.

A 2,048-row block needs 272 KiB of activation masks. Static down masks for 39 layers need 13,578,240 bytes. A separate scan of active BF16 values would visit 11.12 / 44.40 GB. Two 16-bit mask references per update correspond to another 13.90 / 55.62 GB before caching or broadcast. These are logical references. Costing must include production or validation of the masks, branch cost, signed-zero checks, changed occupancy and fallback.

## AC sensitivity

The script pins the [AC-02 means](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) and both earlier dictionary [8K](../../docs/prefill/project-cycle/evidence/tail-8192/verified.json) and [32K](../../docs/prefill/project-cycle/evidence/tail-32704/verified.json) GPU profiles. Transfer only the down interval union as a share of profiled TTFT. The smaller estimate excludes overlaps with all other commands. Assume a skipped fraction f removes f times the selected command time, including its share of unpack, with all other work fixed. This favors skipping. It establishes no accelerator limit or measured saving.

| Input | Current s | Down s | Fraction needed for 3% less current wait | For 30% less than original | For 60% less than original |
|---|---:|---:|---:|---:|---:|
| 8,192 | 8.255 | 1.795–1.823 | 13.59–13.80% | 56.52–57.41% | 226–230% |
| 32,704 | 45.091 | 7.265–7.452 | 18.15–18.62% | 95.44–97.90% | 314–322% |

Even the favorable 30% case needs the equivalent of 615 / 1,039 of 1,088 K16 updates removed uniformly. Add any exposed checking time divided by old down time to the required fraction. For dense weight support and independent scalar zeros, the implied zero rates are 99.78% / 99.98%, accounting for clamped tails. Correlation can completely change this answer. The replay shows 93.75% scalar zeros permitting either 0% or 93.75% empty tiles solely from placement.

## Cheapest evidence to reopen

Count a **nonzero witness** at a single common K coordinate of each K16 step. Inspect one valid row per 16-row group and one decoded weight per 32-column group at that coordinate. If a of 128 activation groups and b of 160 weight groups show a nonzero, at least ab of 20,480 updates contain a nonzero product. All unknown cases count as potentially skippable. For example, a ≥ 122 and b ≥ 152 everywhere would leave at most 9.45% eligible, worth at most 2.09% / 1.56% under the model. This example has no measured input. Distinct eight-word row tags cannot establish these counts.

For a future authorized diagnostic, compute the upper fraction per chunk and layer by averaging over all 1,088 steps. Return only aggregate totals. Weight each by that down command's duration, cap the sum at the union and divide by profile time. Stop below 3% even with free guards. Above it, first require a complete support census and charged guard cost. Any device prototype would also need exact FP32 and BF16 traces including signed-zero cases, all original predictions and active cache bytes, unchanged scores, memory checks and paired whole-request gains. No such trial is authorized here.

~~~sh
D=Research/ProjectFFNSkip
python3 -I -B -S "$D/test_proof.py" -v
python3 -I -B -S "$D/proof.py"
~~~

The standalone script uses only the pinned files listed in PINS and Python's standard library. Coverage arrays follow 3%, 30%, 60%, with exclusive then inclusive estimates. Null means the required fraction exceeds one.
