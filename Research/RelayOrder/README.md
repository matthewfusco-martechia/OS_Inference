# Check the registered cancellation order

Use the unchanged [RelayWitness](../RelayWitness/README.md) library. This separate host targets the first observed cancellation failure in [parity-01](../../Review/docs/prefill/project-cycle2/evidence/parity-01/verified.json). The prior SME arm differed on 448 of 512 FP32 words at K16. The first row starts with 2²⁶, 1, −2²⁶, 1 and the first right column is one. The exact sum is two, scalar FP32 left folding gives one, and the original Metal helper produced positive zero. The control is the registered Metal order.

Reproduce from this directory. OUT is a private empty build directory. The first two commands require only Python 3.10+.

~~~sh
python3 -I -B -S test_order.py -v
python3 -I -B -S order.py > "$OUT/order.mm"
xcrun clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal "$OUT/order.mm" -o "$OUT/order"
~~~

Expected host SHA-256 is c808497644be333e661404afafd55db67ac1c9dc9cc837fc416dc2e7034be09c. The generator pins the original host, oracle, input generator, plan and [first failure](../../Review/docs/prefill/project-cycle2/evidence/parity-01/data/records/03.json). It verifies the full synthetic cancel_a input digest. Each RHS row is constant across both panels. Use zero nibbles, scale one and the original signed BF16 weight as affine bias. Replicate A vertically eight times and B twice. Pad A with positive zeros through K128.

Check all 16 copies per prefix independently in row-major 16×32 blocks. The first two expected digests are the captured K16 and K32 control digests. Only the first raw block was retained. The remaining six steps require bitwise carry through zero products including signed zeros. This padding requirement is an extra invariant. Stop at the first failed block. After every digest passes, use the authenticated final carry for exact FP32 and rounded BF16 checks across the original three passes. Retain all guards and the R/G/E supervisor handshake. Success counts are 8192 coefficients, 65536 prefix words, 16384 final FP32 and 24576 BF16 words.

Three offline tests cover the registered mismatch, signed zero, tile layout and emitted host. The coordinator compiled the generated host offline with clang++ using the command above. Device execution remains unverified. Require the earlier exact control first, then the existing supervised queue with pinned binary and library and all power, load, memory, cancellation and swap checks. A pass covers this cancellation witness only. Preserve the prior failure, stock path and MLX fallback. No role-scale timing, quality or admission claim.
