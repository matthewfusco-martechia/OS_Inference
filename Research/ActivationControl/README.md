# Activation rounding on the M5 Pro

**Retire the promoted activation for service timing.** On the same synthetic gate and up projections the original scalar activation and a standalone build of the frozen vector expression differed at **10,868,729 of 35,651,584 final BF16 positions (30.49%)**. The first mismatch was the third element. No prompt, model, user data or reserved evaluation case was used. A mismatch rate for intermediate values cannot estimate lost answer accuracy or time to first token.

## Why the projection checks missed it

The [seven projection controls](../ProjectionControl/README.md) used one activation implementation on both sides. A common rounding choice could pass both arms. The independent test asked whether that choice reproduces the vector body in [M5UnifiedFFN.swift](../../Review/scripts/first_read/M5UnifiedFFN.swift). Any nonfinite, unstable value, incorrect cast, product mismatch or disagreement with the registered scalar reference blocks timing.

The scalar expression in [control.py](../RelayRoles/control.py) converts the gate to float before the absolute value and exponential. The frozen expression uses the BF16 input directly. MLX's generated utility preamble provides BF16 overloads including one that rounds the exponential result back to BF16. The leading explanation is a change in the points at which rounding occurs.

| Gate | Up | Scalar SiLU | Scalar product | Frozen product |
| --- | --- | --- | --- | --- |
| `0x3e4e` | `0xbf06` | `0x3de3` | `0xbd6e` | `0xbd6c` |

The [CPU study](rounding.py) considers the precision of the exponential result, the sum and the reciprocal. F means binary32 and B means BF16. Only BBB among FFF, BFF, BBF and BBB predicts the observed frozen product at index two. This one example cannot establish intermediate types for every element. The test did not directly observe the frozen kernel's intermediate SiLU.

## Measurement

Two 2,048 × 17,408 projections used input width 5,120, the verified [26.2 reference](../OperandTarget/README.md) and the previous deterministic generators with seeds five and six. A shared seed-five activation input supplies both projections. The host checked all FP32 results for finiteness and every conversion to BF16. It guarded allocations, verified input identities throughout, ran the frozen vector kernel first and compared its entire output against the scalar product. The observer retained counts and one up example per distinct gate, the first discrepancy and five full-plane digests.

| Check | Result |
| --- | ---: |
| Distinct BF16 gate words | 4,657 |
| Repeated gates with inconsistent scalar SiLU | 0 |
| Scalar SiLU differences from the FP32 CPU reference | 0 |
| Scalar final product cast differences | 0 |
| Nonfinite positions | 0 |
| Final product differences from frozen vector kernel | 10,868,729 |

The scalar CPU calculation checked every represented gate. Consistency of repeat occurrences lets the scorer count represented positions. Only the host saw every up operand. Both independent readers confirmed the mismatch. Five samples on the 48 GiB M5 Pro yielded a maximum process estimate of 795,034,752 bytes. The host's maximum live guarded allocation was 727,519,744 bytes. Sampling can miss short peaks. Neither quantity represents a loaded model. External power, 98–100% idle CPU at admission, 0% GPU at admission and no system swap change were recorded for this comparison.

## Build and review

The [aggregate](observed.json) retains the unsuccessful attempts separately. Four system swap-ins stopped the first ticket before compilation. A second isolated build used a typedef alone and failed at the BF16 absolute value overload. The third used the full generated MLX utility preamble, preserving the entire 893-byte function. It built with seven unused-constant warnings in the utility code. All three build steps passed, as did the capture process, reap, supervisor, wrapper and receipt verification. The numerical comparison failed.

The comparison uses Xcode 27.2, Metal 4.0, a 26.2 deployment target and fast math disabled. MLX's live JIT selects Metal 4.1 on this OS. This standalone comparison does not establish which path a live reader selects or equivalence to a complete MLX invocation. Existing dispatch and fallback behavior remain unchanged.

Run from the repository root with Python 3.11 or later.

```sh
python3 -I -B -S Research/ActivationControl/test_reader.py -v
```

The 12 tests cover the first discrepancy, all 65,280 finite gate encodings under the FP32 hypothesis, signed zero, counterexamples, packet bounds and evidence contradictions. [render.py](render.py) reconstructs the host and frozen kernel body in memory. Its optional `compose` accepts local `mlx-generated/utils.cpp` and `mlx/mlx/backend/metal/custom_kernel.cpp` bytes under mlx-swift's `Source/Cmlx`. The preamble is pinned by digest. [reader.py](reader.py) can replay the original private packet against the published summary. Only aggregate data and synthetic fixtures are included. There is no launcher here.

The next decision is whether an explicit BF16 implementation matches the same frozen products and independent intermediate checks on identical inputs. Any divergence keeps the candidate out of timing. Independent attention, active cache, fallback and whole-request checks remain separate requirements.
