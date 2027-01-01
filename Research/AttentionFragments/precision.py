"""Discriminate fragment precision on synthetic inputs. No device or process interface."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack, unpack_from
import runpy


def need(value, reason):
    if not value:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


# Only the float-by-bfloat, float-accumulating non-transposed fragment changes.
CONTROL='a0261751ab649333037c3d1f243b45f1d8cbd66a8c01031826c0ec5feab33c3a'
STRICT='f3d174f392d4485c48ff0b1df3deb557b001839d6298d8cfa85a34a47a5bfc5c'
BEFORE=b"""      const thread dtype_frag_t<BType>& Bn1,
      metal::bool_constant<transpose_b>) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        transpose_a,
        transpose_b,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);"""
AFTER=b"""      const thread dtype_frag_t<BType>& Bn1,
      metal::bool_constant<transpose_b>) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        transpose_a,
        transpose_b,
        !(metal::is_same_v<AType, float> && metal::is_same_v<BType, bfloat> &&
          metal::is_same_v<CType, float> && !transpose_a && !transpose_b),
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);"""

def strict(source):
    need(type(source) is bytes and digest(source)==CONTROL,'expected original source')
    need(source.count(BEFORE)==1 and AFTER not in source,'descriptor count')
    start=source.index(b'  METAL_FUNC static constexpr void mma(')
    end=source.index(b'\n  }',start)
    need(BEFORE in source[start:end] and b'const thread dtype_frag_t<BType>& Bn1' in source[start:end],'first overload')
    result=source.replace(BEFORE,AFTER)
    need(digest(result)==STRICT and result.replace(AFTER,BEFORE)==source,'descriptor scope')
    return result


@lru_cache(maxsize=1)
def control():
    source = Path(__file__).resolve().with_name("attention40.py")
    need(digest(source.read_bytes()) == "bf992b3d10e8339e2fac076700c67f5b7a13d0f2a75d6255e5af1119dcda815e", "fixture generator")
    return runpy.run_path(str(source))


def _weights(wire, head, panel):
    def value(k, column):
        offset = 720896 + 256 * ((16 * panel + k) * 8 + head // 5) + 2 * column
        return round(unpack("<f", b"\0\0" + wire[offset:offset + 2])[0] * 32)
    return [[value(k, c) for k in range(16)] for c in range(128)]


def _coefficients(wire, group, row, panel):
    base = 786432 + 8192 * group + row * 128 + panel * 64
    return [round(v * 8192) for v in unpack_from("<16f", wire, base)]


def _offset(group, row, panel):
    return 131072 * group + 65536 + panel * 32768 + 512 * row


def _dots(values, coeffs):
    return [sum(a * b for a, b in zip(column, coeffs, strict=True)) for column in values]


def trunc11(n):
    """Round a nonnegative multiple n/8192 toward zero at 11 significant bits."""
    need(type(n) is int and 0 <= n <= 8192, "outside the fixture")
    skip = max(0, n.bit_length() - 11)
    return (n >> skip) << skip


@lru_cache(maxsize=1)
def predict_truncated():
    """Forward diagnostic only. Never the expected result for acceptance."""
    a = control()
    wire, full = a["fixture"]()
    out = bytearray(full)
    for j, h in enumerate(a["HEADS"]):
        carry = [[0] * 128 for _ in range(64)]
        for panel in range(2):
            values = _weights(wire, h, panel)
            for row, state in enumerate(carry):
                p = [trunc11(n) for n in _coefficients(wire, j, row, panel)]
                offset = _offset(j, row, panel)
                for c, dot in enumerate(_dots(values, p)):
                    state[c] += dot
                    out[offset + 4*c:offset + 4*c + 4] = pack("<f", state[c] / 262144)
                    if panel == 1:
                        start = 524288 + 256 * (row * 40 + h) + 2 * c
                        word = unpack_from("<I", out, offset + 4*c)[0]
                        out[start:start + 2] = pack("<H", round(word / 65536))
    return bytes(out)


def _inverse(matrix):
    # Establish the first 16 columns of V span the full 16-dimensional
    # coefficient space, using exact fractions for an unambiguous rank test.
    rows = [[Fraction(v) for v in col] + [Fraction(int(i == t)) for t in range(16)]
            for i, col in enumerate(matrix[:16])]
    for k in range(16):
        pivot = next((i for i in range(k, 16) if rows[i][k]), None)
        need(pivot is not None, "singular basis")
        rows[k], rows[pivot] = rows[pivot], rows[k]
        v = rows[k][k]
        rows[k] = [t / v for t in rows[k]]
        for i in range(16):
            if i == k:
                continue
            factor = rows[i][k]
            rows[i] = [x - factor*y for x, y in zip(rows[i], rows[k], strict=True)]
    # A common denominator makes the per-row solves inexpensive and exact.
    from math import lcm
    basis = [r[16:] for r in rows]
    denom = lcm(*(x.denominator for row in basis for x in row))
    return denom, [[int(x * denom) for x in row] for row in basis]


def infer(raw):
    """Recover effective P from two consecutive FP32 carry planes, never from a guessed P."""
    a = control()
    need(type(raw) is bytes and len(raw) == a["SIZE"], "complete capture")
    wire, _ = a["fixture"]()
    deltas, mapping = Counter(), {}
    systems = truncations = 0
    for j, h in enumerate(a["HEADS"]):
        for panel in range(2):
            values = _weights(wire, h, panel)
            denom, basis = _inverse(values)
            for row in range(64):
                offset = _offset(j, row, panel)
                after = unpack_from("<128f", raw, offset)
                before = unpack_from("<128f", raw, offset - 32768) if panel else (0,) * 128
                signal = [(y-x)*262144 for y, x in zip(after, before, strict=True)]
                need(all(v.is_integer() for v in signal), "off-grid carry")
                signal = list(map(int, signal))
                numerators = _dots(basis, signal[:16])
                need(all(n % denom == 0 for n in numerators), "off-grid coefficients")
                recovered = [n // denom for n in numerators]
                need(_dots(values, recovered) == signal, "mismatch on unused columns")
                systems += 1
                for x, y in zip(_coefficients(wire, j, row, panel), recovered, strict=True):
                    need(mapping.setdefault(x, y) == y, "inconsistent coefficient mapping")
                    deltas[str(y-x)] += 1
                    truncations += int(y == trunc11(x))
    return dict(systems=systems, distinct=len(mapping), coefficients=sum(deltas.values()),
                trunc11_matches=truncations, deltas=dict(deltas))
