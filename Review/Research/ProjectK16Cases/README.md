# Synthetic K16 prefix checks

This optional arithmetic screen uses Python 3.10+ and the standard library.
It requires no model, hardware access or saved native traces. Run from the project root.

```sh
D=Research/ProjectK16Cases
python3 -I -B -S "$D/test_cases.py" -v
python3 -I -B -S "$D/cases.py" | shasum -a 256
```

The generated compact JSON with a final LF must match [summary.json](summary.json)
and SHA-256 `62ea2af76d4ed817ad19fb5964f63e53d39c79407cee9f623c347a0b7f615ab4`.
Each entry binds the name, shape, input bytes and any exact control output.
The generator also enforces this pin in memory.

Each 1,536-byte panel contains little-endian BF16 A[16][16] followed by B[32][16],
both row-major with contiguous K. Start each case with positive zero C[16][32].
In increasing panel order, update C with A times B transposed. Append **all**
512 row-major little-endian FP32 words after every panel, 2,048 bytes per step.
The nine cases total 1,430 panels and 2,196,480 input bytes. Each route returns
2,928,640 bytes of complete prefixes.

| Case in order | Panels | K | Purpose |
|---|---:|---:|---|
| layout | 1 | 16 | Signed permutation with 512 distinct exact magnitudes |
| carry | 3 | 48 | Dense exact integer updates, dyadic carry and cancellation |
| cancel_a | 2 | 32 | Sensitive A terms within and across a panel boundary |
| cancel_b | 2 | 32 | Same witnesses on B |
| ties | 3 | 48 | Even and odd halfway cases and neighboring values |
| mixed_tail | 3 | 48 | Live M,N,K of (16,32,16), (15,31,16), (11,17,13) with signed zero padding |
| qk | 8 | 128 | Mixed finite QK operands |
| projection | 320 | 5,120 | Expanded synthetic dyadic affine4 weights with 64-wide groups |
| down | 1,088 | 17,408 | Full down width and wider synthetic activation range |

```python
import runpy
suite = runpy.run_path("Research/ProjectK16Cases/cases.py")
ordered_inputs = suite["cases"]()                 # [(name, bytes), ...]
control = suite["oracle"]("carry")                # exact prefixes
check = suite["verify"]("carry", control, control)
assert check["passed"]
```

For measured data, supply the two full prefix byte streams to `verify` in fixed
route order. Preserve failures at every step. Require both exact controls, then
bit equality throughout the seven diagnostics. The checker rejects missing bytes,
extra bytes and nonfinite results. Differences include signed zero and report the
first zero-based panel, row and column. In each control comparison the right-hand
bits are the exact reference. The caller must enforce the complete ordered suite
and actual dispatch on each side.

The control oracles use closed forms. Tests independently multiply the packed
inputs in fixed point. Other cases have no selected reference reduction order.
For example, `[2^26, 1, -2^26, 1]` dotted with ones gives 1 with sequential
FP32 addition and 0 with rounded adjacent pair sums. These examples distinguish
possible implementations. Agreement alone cannot rule out shared bugs or
establish BF16 conversion, FP32-left PV, partial-tile bounds, model parity,
throughput or overlap. See [Heterogeneous](../ProjectHeterogeneous/README.md).
