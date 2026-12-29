# SME BF16 prefix check

This standalone CPU command can reject arithmetic compatibility with an
ordered Metal K16 projection. It never selects a reader or measures speed.
The [joint split budget](../ProjectHeterogeneous/README.md) stays conditional
even if these finite cases agree.

## Wire

`sme-parity PANELS` accepts one canonical decimal integer from 1 to 1088.
Send exactly that many records on stdin and close it. All bytes are
little-endian. There are no headers or strides between records.

| Direction | Per panel | Contents in order |
|---|---:|---|
| stdin | 1,536 bytes | BF16 A[16][16], then BF16 B[32][16], row-major with K last |
| stdout | 2,048 bytes | FP32 C[16][32], row-major after the full K16 panel |

Start a new process for each independent case. C starts at positive zero
once, then carries across every panel. The operation is A times B-transpose.
For each successive pair k,k+1, lane 2i+j contains input row i at k+j.
Two BF16 outer-product instructions per pair update FP32 ZA tiles covering
columns 0–15 and 16–31. The horizontal stores preserve both accumulators.
No BF16 narrowing occurs on output. Compare every FP32 bit after **each**
panel, including the sign of zero. The hardware's pair arithmetic may
disagree with Metal even when every input BF16 is exact and all indices
and pair addresses are correct.

Accept only exit 0, exactly 2048 × PANELS stdout bytes and the sole stderr
line `SME_PARITY 1 PANELS 64 0 0\n` with the decimal count substituted.
The last three values are active streaming vector length in bytes and the
checked entry and exit FPCR. Treat all other outcomes, including a signal,
timeout, short write, `SME_REJECT reason` or unknown stderr, as unusable.
Preserve the failure. Never score partial output.

The baseline arm64 caller checks the Apple M5 Pro name, FEAT_SME,
FEAT_SME2, SME_B16F32, FEAT_BF16, FEAT_EBF16 and 64-byte maximum SVL via
public sysctl keys before entering the sole SME-enabled function. That
function requires 64 active bytes and 16 FP32 lanes. FPCR must read zero
before, inside and after the call. The executable does not set FPCR or
enable extended BF16 arithmetic. Finite operands keep their raw bits,
including subnormals. Nonfinite operands or stored outputs reject the whole
case. Neither input validation nor the FPCR checks imply identical subnormal,
rounding or intermediate behavior on the other device.

## Reproduction

Portable tests exercise the independent lane model and signed zero, swapped
halves, reversed pair, lost carry, malformed length and file pins.
They do not invoke the native command.

```sh
python3 -I -B -S Research/ProjectSMEParity/test_fixture.py
```

For the coordinator's separate supervised trial only, use a new private
scratch directory `$S`. Build with Apple Clang 21 and record the resulting
executable digest. The inspected Clang 21 resource header SHA-256 values are
`47f2f45580ba3cc347c0989e8318438a4c1d07a12285198b0a9930e1d467698f`
for arm_sme.h,
`83c07e7d956f868bcd72b673750994264978005f173b09df1e85b09f68d498ce`
for arm_sve.h and
`87f7bc1cb7aa53a85347bd4e1855cccd45599408bb106e66515519c1033a6a3d`
for arm_bf16.h.

```sh
set -eu
P=Research/ProjectSMEParity
D=/Applications/Xcode.app/Contents/Developer
"$D/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++" \
  -std=c++17 -target arm64-apple-macos15.0 \
  -isysroot "$D/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk" \
  -Wall -Wextra -Werror -O2 -ffp-contract=off -fno-fast-math \
  -fno-vectorize -fno-slp-vectorize -fno-modules \
  "$P/sme.cpp" -o "$S/sme-parity"
shasum -a 256 "$S/sme-parity"
python3 -I -B -S "$P/fixture.py" input > "$S/mapping.in"
"$S/sme-parity" 3 < "$S/mapping.in" > "$S/mapping.out" 2> "$S/mapping.err"
printf 'SME_PARITY 1 3 64 0 0\n' | cmp - "$S/mapping.err"
python3 -I -B -S "$P/fixture.py" check < "$S/mapping.out"
```

The mapping case selects every K via a signed row permutation in each
panel. Absolute cumulative values are bounded by 3 × 16 × 116, so every
integer sum is exact in FP32. Require the same known answer on Metal before
testing cancellation, dynamic range, asymmetric tail patterns and multiple
K16 prefixes. A mismatch rejects this specific arithmetic. Passing allows
only further testing, including activation, KV, actual concurrent speed
and memory checks. There is no alternative arithmetic or benchmark here.
