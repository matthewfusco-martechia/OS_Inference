# RelayPanel fails its first query prefix comparison

**Retire this design from timing.** The order-sensitive microtest passed. The first full-size query stripe then disagreed on the first byte of its first K16 accumulator. Zero projection roles completed. The mixed service comparison did not run. Keep the standard reader and MLX fallback unchanged.

## What passed

[Order attempt 06](../RelayOrder/README.md) exercised the registered cancellation witness on synthetic 128×64 outputs with K128. The three passes verified 8,192 decoded coefficients, 65,536 prefix words, 16,384 final FP32 words and 24,576 final BF16 words. Two observations gave a sampled process peak of 71,893,592 bytes for this small host. The wrapper, supervisor, child and reap statuses were all zero and containment was confirmed. The original verifier did not run. Independent replay of the matched attempt passed. Preserve the [earlier admission refusals](../RelayAdmission/README.md) and [prior verifier limitation](../RelayReceipt/README.md).

This witness repeats one input pattern with constant weights per output column. It cannot establish agreement for varied G64 groups or actual projection widths.

## What failed

[The seven-role host](../RelayRoles/roles.mm) began the query projection at M2048, N5120, K5120. The full reference conversion check returned before the stripe starting at column zero. The 32-column diagnostic checked its 163,840 BF16 coefficient witnesses and verified finite reference carries before comparing the two prefix buffers. The coefficient witness samples the bank of the first row group. It cannot prove which coefficients the matrix operation consumed.

| First recorded discrepancy | Value |
|---|---|
| K interval | 0 through 15, starting with positive zero |
| Output index | Row 0, column 0 |
| Byte in little-endian FP32 prefix stream | 0 |
| Registered helper side | `0x80` |
| Relay diagnostic side | `0xa0` |

Only the first differing byte was retained. Neither complete FP32 word, ULP distance nor the total number of mismatches is known. The stripe-to-full comparison comes later in the host and was never reached. The compact projection, subsequent roles, activation, predictions and cache state were not verified by this attempt.

## Exact scalar check

Replay the [query fixture](../RelayRoles/fixture.hpp) with seed 1. The first group uses scale 174/65,536 and bias −1,472/65,536. Decode the first two packed words low nibble first, then round each coefficient to BF16 with ties to even. The first 16 activation numerators use units of 2⁻⁷ and the rounded weights use units of 2⁻¹⁶. The integer products sum to 553,530 in units of 2⁻²³. Their absolute values sum to 722,914 in the same units.

Every subtotal is bounded by that absolute sum, below 2²⁴, and is an exact binary32 number. Thus any ordinary FP32 addition order on these products gives 553,530 / 8,388,608, or **`0x3d8723a0`**. The relay byte agrees with the scalar low byte. The reference byte differs. This excludes ordinary FP32 reassociation of the intended operands as the sole explanation. It cannot establish the native accumulator precision, operand delivery, register layout or correctness of either entire device result. Of 512 scalar words in the first tile, 108 end in `80` and six end in `a0`.

Both first-stripe offsets are zero. The generated control uses the registered [K16 fragment map](../../Review/Research/ProjectMatrixParity/capture.metal) with row-major reads. The reference binds shape and prefix at slots 5 and 4. The diagnostic binds them at 6 and 8. Source inspection found no reproducible argument mismatch. A scalar oracle cannot replace the registered helper for exact engine equivalence.

## Independent observation failure

The valid startup observation was 1,966,488 bytes. The next poll retained only an all-zero total and lacked the required mapped-file row after the diagnostic emitted its mismatch. The group-existence probe returned EPERM during cleanup. The supervisor exited 1. Child exit, final containment and peak memory remain unknown. Neither zero nor the startup value is a valid peak. This observation failure cannot explain away the already emitted arithmetic mismatch.

## Reproduce offline

From this directory with Python 3.10 or later, run

~~~sh
python3 -I -B -S reconstruct.py
python3 -I -B -S test_reconstruct.py -v
~~~

The [redacted record](record.json) preserves the observed counts and limits. The checks pin the public fixture and host, regenerate both diagnostic sources and the order host in memory, and reconstruct the scalar tile. Five tests cover rounding, alternate FP32 addition orders, source identities, changed control counts, swapped bytes and unsupported success claims. They validate the aggregate and arithmetic. They cannot authenticate omitted private observations.

If a later independent investigation needs to localize this failure, begin with the single 16×32×16 tile. Compare the complete signed words and the two operands as consumed against the original staged helper and its row-major reference adapter. This separates a binding or layout discrepancy from differences inside the matrix operation before considering the extra traffic of a full projection. Preserve an independently readable terminal status even on early exits. No retiming or service launch follows from this study.
