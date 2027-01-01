"""Count BF16 disagreements at the two context offsets of the first layer only."""
from hashlib import sha256
import math
import struct

M = 2048
Q = M * 40 * 128 * 2
K = M * 8 * 128 * 2
PACKED = M * 8 * 2 * (64 + 4 + 4)
NATIVE = 88 * 64
STOCK = 0
ROOM = 8 * 9728 * 2 * (64 + 4 + 4)


def require(ok):
    if not ok:
        raise ValueError("context proof")


def decode(n):
    return struct.unpack('<f', struct.pack('<I', n << 16))[0]


def tally(a, b, size):
    """Consume two current stream spans in bounded pieces. Signs of zero count."""
    require(type(size) is int and size > 0 and not size % 2)
    mismatch = adjacent = signs = 0
    peak = 0.0
    first = None
    for start in range(0, size, 65536):
        n = min(size - start, 65536)
        left, right = a.read(n), b.read(n)
        require(len(left) == len(right) == n)
        left = struct.unpack(f'<{n//2}H', left)
        right = struct.unpack(f'<{n//2}H', right)
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            require((x & 0x7f80)!=0x7f80 and (y & 0x7f80)!=0x7f80)
            if x == y:
                continue
            if first is None:
                first = start//2 + i
            mismatch += 1
            if (x ^ y) >> 15:
                signs += 1
            elif abs(x-y) == 1:
                adjacent += 1
            peak = max(peak, abs(decode(x) - decode(y)))
    return dict(words=size//2, unequal=mismatch, sign_bit_different=signs,
                one_step_same_sign=adjacent, largest_absolute_delta=peak, first=first)


def identity(source, size, expected):
    source.seek(0)
    h = sha256()
    total = 0
    while block := source.read(1<<20):
        total += len(block)
        require(total <= size)
        h.update(block)
    require(total == size and h.hexdigest()==expected)


def contexts(native, stock, *, reference_sha, observed_sha):
    """Private descriptors must already have passed the trial and layout checks."""
    def verify():
        identity(native, 261101056, reference_sha)
        identity(stock, 148242432, observed_sha)
    verify()
    n, s = NATIVE, STOCK
    stats = []
    for chunk in range(2):
        # Q K V followed by live plus preceding expanded K and V.
        prefix = Q + 2*K + 2*(chunk+1)*K
        native.seek(n + prefix)
        stock.seek(s + prefix)
        stats.append(tally(native, stock, Q))
        n += prefix + Q + PACKED
        s += prefix + Q + ROOM
    require(2*n-NATIVE == 261101056 and s == 148242432)
    verify()
    return stats


def clear_low_bits(probability):
    """Hypothesis only. Apply to a numerator input and preserve the denominator."""
    require(math.isfinite(probability) and 0 <= probability <= 1)
    bits, = struct.unpack('<I', struct.pack('<f', probability))
    return struct.unpack('<f', struct.pack('<I', bits & 0xffffe000))[0]
