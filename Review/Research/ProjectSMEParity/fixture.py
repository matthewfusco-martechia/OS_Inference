"""Public exact-integer orientation and prefix fixture. No target execution."""
import struct
import sys

PANELS = 3


def bf16(n):
    bits, = struct.unpack("<I", struct.pack("<f", n))
    if bits & 0xffff:
        raise ValueError("inexact BF16 input")
    return struct.pack("<H", bits >> 16)


def mapping():
    """Return raw (stdin, stdout) bytes for one PANELS invocation."""
    data, expected = bytearray(), bytearray()
    carry = [[0] * 32 for _ in range(16)]
    for t in range(PANELS):
        # A permutes every K into exactly one row. B differs across both halves.
        selector = [(5*r + 3*t + 1) % 16 for r in range(16)]
        scale = [(1 + r) * (-1 if (r+t) % 2 else 1) for r in range(16)]
        b = [[(31*c + 19*k + (t+1)*(c+5)*(k+7)) % 233 - 116
              for k in range(16)] for c in range(32)]
        for r in range(16):
            for k in range(16):
                data += bf16(scale[r] if selector[r] == k else 0)
        for column in b:
            for x in column:
                data += bf16(x)
        for r in range(16):
            for c in range(32):
                carry[r][c] += scale[r] * b[c][selector[r]]
                expected += struct.pack("<f", carry[r][c])
    return bytes(data), bytes(expected)


def check(result):
    expected = mapping()[1]
    if type(result) is not bytes or result != expected:
        raise ValueError("wrong orientation, carry, length or arithmetic")


if __name__ == "__main__":
    if sys.argv[1:] == ["input"]:
        sys.stdout.buffer.write(mapping()[0])
    elif sys.argv[1:] == ["check"]:
        check(sys.stdin.buffer.read(2048 * PANELS + 1))
        print("SME_MAPPING 3 1536")
    else:
        raise SystemExit("expected input or check")
