"""Conditional rejection test only. No Metal semantic authority or dispatch."""
from fractions import Fraction as F
from math import ceil, isfinite
from struct import pack, unpack


def rational(bits):
    return F(unpack(">f", pack(">I", bits))[0])


def tolerance(bits, q):
    """Strict per-product bound A*W at one FP32 accumulator, or zero (deny)."""
    if type(q) is not int or q not in (1280, 4352) or type(bits) is not int or not 0 <= bits < 2**32:
        raise ValueError("unsupported shape or word")
    bits &= 0x7fffffff
    # Reject zero, subnormals, specials and BF16 centers without two finite neighbors.
    b = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    if not 0x0080 < b < 0x7f7f:
        return F(0)
    p = rational(bits)
    left, center, right = (rational((b+d) << 16) for d in (-1, 0, 1))
    margin = min(p-(left+center)/2, (center+right)/2-p)
    gamma = F(q, 2**24-q)
    return max(F(0), (margin-gamma*p) / (q*(1+gamma)))


def witness_veto(bits, q, x, w):
    """One suffix activation/decoded weight pair suffices to *reject* this bound."""
    if not isfinite(x) or not isfinite(w):
        return True
    return abs(F(x)*F(w)) >= tolerance(bits, q)


def veto_count(q):
    """How many of the 2**23 FP32 values in [1,2) fail even before A*W?"""
    g = F(q, 2**24-q)
    survivors = 0
    for b in range(128, 257):
        # Centers and midpoints in units of 2^-23. Binade edges are asymmetric.
        lo = b*65536 - (16384 if b == 128 else 32768)
        hi = b*65536 + (65536 if b == 256 else 32768)
        start = max(2**23, lo//(1-g) + 1)
        end = min(2**24, ceil(hi/(1+g)))
        survivors += max(0, end-start)
    return 2**23 - survivors


def report():
    return {str(q): dict(
        max_aw_exclusive_at_abs_p_1=float(tolerance(0x3f800000, q)),
        rejected_zero_bound_words=veto_count(q), binade_words=2**23,
        failed_middle_word=witness_veto(0x3f808000, q, 0, 0),
        failed_product=witness_veto(0x3f800000, q, 1/512, 1/512))
        for q in (1280, 4352)}
