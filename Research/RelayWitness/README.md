# RelayPanel arithmetic witness

Hold device admission pending reviewed build and the existing exclusive M5 Pro supervisor. This synthetic diagnostic has no model, cache, reusable inputs, timing gate or authority to start the device. It tests the [panel](../RelayPanel/relay.metal) on a deliberately smaller 123×64 output with K128. The second row tile backs up five rows. Two K64 iterations exercise bank replacement. The source generator retains the original kernel verbatim and appends a diagnostic copy with coefficient and K16 taps.

From this directory, with OUT pointing at a private empty scratch directory, the offline checks and build are

~~~sh
set -e
python3 -I -B -S test_source.py -v
python3 -I -B -S source.py > "$OUT/relay.metal"
xcrun metal -std=metal4.0 -fno-fast-math -c "$OUT/relay.metal" -o "$OUT/relay.air"
xcrun metallib "$OUT/relay.air" -o "$OUT/relay.metallib"
xcrun clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal check.mm -o "$OUT/check"
~~~

The two Python source and integer checks passed. Generated source SHA-256 is bd3423cebf1c3a45022fcdeceadb6bf263f59738d074ff46cc2a26882b3e9a24. Build and device validation are separate gates. The supervisor must verify executable and library identities and enforce all existing reservation, load, swap, power, memory, timeout and cancellation rules. The CLI accepts a metallib path and optional trailing --barrier. With this flag read one R byte after CPU fixture setup, sample startup and send one G byte. Read one JSON line, sample final memory while buffers remain live, then send one E byte. No line terminators on the control bytes. Require the complete expected result and zero exit. An interrupted handshake is a failure even after JSON.

Inputs are small integers, with affine coefficients rounded to nearest even BF16 before multiplication. All coefficients remain multiples of 1/128. Absolute products summed in units of 1/128 stay below 128×7×2048, within exact FP32 integer range even with reassociation. The second K16 prefix (at K32 of each output) must cancel to positive zero. Compare raw bytes including signs, input integrity and 256-byte guards. Pass zero checks all 8192 decoded coefficients from the first row group, all 62976 FP32 prefixes, final FP32 and BF16. Pass one checks both final planes without added taps. Pass two checks compact BF16 and untouched FP32 poison. Stop at first mismatch and retain pass, buffer and offset. Reject missing writes or any failed command.

A pass screens indexing and conversion only. Exact dyadic sums cannot distinguish FP32 reduction trees. Require separate order-sensitive control witnesses, real role shapes, full predictions, active state and whole-task checks before integration. No engine change or latency credit.
