# Can a packed dot product apply the scale after accumulation?

**Stop this route before a device test.** An integer dot and an activation sum discard information needed by the current BF16 round. Even all four independent bit-plane sums fail on one legal 16-channel input. This rules out a class of exact shortcuts, without claiming a hardware ceiling or excluding a different nonlinear decoder.

## One counterexample

The [packed weight loader](../../scripts/first_read/m5_packed_source.py#L23) casts each scale-times-code-plus-bias result to BF16 before the ordered K16 contraction. The [fused gate/up helper](../../scripts/first_read/m5_unified_fusion_source.py#L37) retains that loader and rounds both products again before activation. The [pinned quantizer](../ProjectG32Metal/README.md#release-arithmetic-cross-check) permits a positive edge of 1, a minimum of 0, a scale of −1/15 stored as BF16 −137/2048 and a bias of 1.

Take codes 0, 1, 14, 15. The four decoded levels in units of 1/2048 are 2048, 1912, 130 and −7. Pad these two activation rows with zeros through K16 and through the remaining weights. Each reference dot has only two nonzero products. The products and their sum are exact in FP32 and the final values are distinct even in BF16.

| Activations | Sum | Integer dot | Bit-plane dots, low first | Reference output |
| --- | ---: | ---: | --- | ---: |
| 1, −1, 0, 0 | 0 | −1 | −1, 0, 0, 0 | 136/2048 |
| 0, 0, 1, −1 | 0 | −1 | −1, 0, 0, 0 | 137/2048 |

Any function of those shared statistics and the same metadata returns the same answer for both rows. Moving scale and bias after the dot gives 137/2048.

* **More code features.** For 24 calibration pairs, the matrix of the 16 rounded levels has rank 15 by rational elimination. A representation as a linear combination of fixed functions of the code, with metadata-dependent coefficients, needs at least 15 functions including any constant. This is a bound on linear representations. It says nothing about the number of instructions for a lookup or the speed of dedicated hardware.
* **Remap each code to an integer.** Suppose one affine grid must exactly represent all rounded levels without a per-value rounding step. In the example the gcd of the level differences in 1/2048 units is 1. The range spans 2,055 intervals, requiring at least 12 bits. A uniform 12-bit repack of the 39 full FFN layers alone takes 14.57 GiB before metadata. This eliminates a fully resident general repack under 12 GiB. Variable-width coding and streaming have separate costs. Among 1,024 synthetic endpoint pairs, 925 need over eight bits. This stress family is deliberately constructed and provides no estimate of checkpoint frequencies.

## When could an exact fallback help?

Use the [paired AC residual controls](../ProjectAmdahl/README.md) and transfer only the exclusive command shares from the [separate dictionary trace](../ProjectBlockBudget/README.md). For consistency both shares use profiled TTFT, 13.292 and 28.125 microseconds longer than the command windows. Each subtotal is modeled, not a new trace. FFN and projection scenarios overlap and must never be added.

| Prepared input | Original / current s | Seconds needed for 30% / 60% | Modeled FFN s | FFN coverage needed at 2× for 30% | Still needed for 60% at 2× full FFN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 10.134 / 9.218 | 2.125 / 5.165 | 6.170 | 68.87% | 2.080 s |
| 32,704 | 48.937 / 43.952 | 9.696 / 24.377 | 21.331 | 90.91% | 13.712 s |

An exact fast path covering fraction p of eligible time T at speed S saves at most p × T × (1 − 1/S) if checking and fallback cost nothing and other work is fixed. If an entire 64-output panel needs 64 independently supported coefficient groups of equal cost, eligibility would need to reach 99.42% and 99.85% per group for the 30% milestone at 2×. Independence is illustrative. A real decision must count actual supported panels and charge all routing, unpacking and completion. At 32K even a 4× path covering **every** projection still leaves 4.557 s to cut from attention or other stages for 60%.

The [device-tensor](../ProjectDeviceMatrix/evidence/mtx-02/README.md), [palette](../ProjectPalette/evidence/pal-01/README.md) and [overlap](../ProjectDualStream/evidence/dual-01/README.md) probes missed their gates. The newer [dedicated-loader screen](../ProjectProducers/README.md), archived as prod-01 with evidence digest `dcc6261f31e699b088af9203de74d9d003f2ce858170d7b667bfc00c0a0bfd99`, passed 480 word comparisons but lost all six shape medians at each length. Full blocks took 15.83% and 11.46% longer. Retain the packed controls. Reopen only for an implementation that reproduces both witness rows, preserves the BF16 decoder and ordered FP32 words throughout, and shows sufficient covered time at a measured all-in rate.

The new native-width generator at `14d9ba85` changes the **key cache** grouping and its decoder. Projection weights still use 64 channels in either build. Thus the arithmetic test applies to both. All request seconds above are earlier G64 estimates. Only separate matched processes can measure K32, with each output compared to its own profile.

## Offline reproduction

```sh
D=Research/ProjectExactCodes
python3 -I -B -S "$D/test_proof.py"
python3 -I -B -S "$D/proof.py" | cmp - "$D/report.json"
# Optional separate checkouts for the latest producer receipt and width generator
python3 -I -B -S "$D/proof.py" --cycle ../project-cycle2 --width ../project-fast-k32 | cmp - "$D/report.json"
```

The default proof needs four pinned repository files listed in [proof.py](proof.py). It reads no model, prompts or device information. The optional check verifies the separate producer report and native-width source hashes without copying them here.
