# Observe fitted K32 keys through both readers

This isolated stage tests whether the [synthetic operand probe](../ProjectFitOperand/README.md) can be embedded in a real K32 / V64 reader without moving the control. The [trial](../ProjectFitTrial/README.md) pins the synthetic evidence and tests question quality separately. A stage digest or passing arithmetic test alone does not establish a model result.

## What can change

Each of the 40 layers writes 16 prompt chunks and a final single token. Off keeps the original coefficients and collects the fixed observations. Shadow also evaluates the Metal fit but retains the original outputs. Fit may use the replacement K scale and bias for multirow writes. The packed codes, value writer, direct attention within a chunk, final singleton and decoder writes keep their original algorithms. A change to attention can propagate to later hidden states and inputs. Equal codes on different inputs are not assumed.

Shadow and fit must account for all 41,859,840 groups over 640 passes and verify 4,480 buffer guards. The fitter uses the synthetic probe’s pinned Metal program, safe math and source-checked buffer guards. The reader rejects an unsupported device, a missing power guard, an unrecognized prefill rounding rule or an incomplete run.

## What is observed

The position is fixed before seeing the prompts. For every layer, the first row of the first KV head supplies 128 values. At offset 2,044 the MLX history check compares those BF16 words against reconstruction using the arithmetic identified by the synthetic probe. At the first decoder read the native kernel writes the actual FP32 words for the same coordinates into a guarded 32 KiB buffer. Both generic and grouped paths contain the check. Each reader supplies 5,120 comparisons. The receipt reports counts and digests. It excludes the underlying tensors and cache contents.

The check compares operands to stock reconstruction on the **same layer inputs**. It samples one fixed position per layer. It cannot certify every word across the checkpoint. The [question checks](../ProjectFitTrial/README.md) also require matched controls and complete state receipts. The extra materializations, readbacks and guards make these clocks ineligible for performance credit.

## Offline verification

From the research root, the portable command exercises the stage without model data. On the research Mac, the second command also verifies the immutable sibling source, parses the generated Swift and compares optimized CPU arithmetic for both rounding orders. Neither command loads weights or dispatches a GPU kernel.

~~~sh
python3 -I -B -S Research/ProjectFitRead/test_stage.py
python3 -I -B -S Research/ProjectFitRead/test_stage.py --source ../qwen-prefill --swift
python3 -I -B -S Research/ProjectFitRead/stage.py --source ../qwen-prefill
~~~

Expected stage digest `fb5360e03e0f38f6523e64d2d6497bc979ffc0db5ecc66a757efd1f865a7a2b8`. For a registered build, pass a new private directory with `--out` and recheck it with `--check` after compilation. Require the pinned Release dependencies and the observed synthetic result before starting any model trial. Preserve a failed attempt and its remaining unattempted controls.
