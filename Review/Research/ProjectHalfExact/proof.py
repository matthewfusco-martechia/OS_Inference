"""Conservative reciprocal power-of-two conversion and synthetic fixture generator."""
import math
import struct
from functools import lru_cache

MOTIFS = ((0,7,8),(7,8,9),(0,15,8),(0,8,16),(8,15,16),(15,16,24),(16,23,31))
TESTS = ("cancellation", "dyadic", "mixed", "shift_or_edge", "bypass")
LIMIT = 8


def bounds(words, left):
    """Intersection of exact-normal intervals for one operand, including signed zeros."""
    lo, hi = -LIMIT, LIMIT
    for w in words:
        if type(w) is not int or not 0 <= w <= 65535:
            raise ValueError("BF16 word")
        mag = w & 0x7fff
        if mag:
            e = mag >> 7
            lo = max(lo, 113-e if left else e-142)
            hi = min(hi, 142-e if left else e-113)
    return lo, hi


def choose(a, b, pv=False):
    """Preserve the exact FP32 left operand for PV and require a zero shift."""
    if pv:
        for x in a:
            if type(x) is not int or not 0 <= x < 2**32:
                raise ValueError("FP32 word")
            if x&0x7fffffff and not 79 <= ((x>>23)&255) <= 175:
                return None
    xl, xu = (0,0) if pv else bounds(a, True)
    wl, wu = bounds(b, False)
    lo, hi = max(xl, wl), min(xu, wu)
    return min(hi,max(0,lo)) if lo <= hi else None


def value(word):
    return struct.unpack("<f", struct.pack("<I", word << 16))[0]


def recode(word, shift):
    """Produce IEEE binary16 bits and cross-check against an independent RNE conversion."""
    lo, hi = bounds((word,), True)
    if type(shift) is not int or not lo <= shift <= hi:
        raise ValueError("uncertified operand")
    m = word & 32767
    result = (word & 32768) | ((m + (shift-112)*128)*8 if m else 0)
    reference = struct.pack("<e", math.ldexp(value(word), shift))
    back = math.ldexp(struct.unpack("<e", reference)[0], -shift)
    if struct.pack("<H",result) != reference or struct.pack("<f", back) != struct.pack("<I", word << 16):
        raise ValueError("lossy conversion")
    return result


def u32(x):
    return struct.unpack("<I", struct.pack("<f",x))[0]


def element(i, kind, left, rows, pv):
    # The dyadic and mixed cases are the hot-01 inputs. PV keeps all FP32 mantissa bits.
    x = ((i+1)*747796405 + (13 if left else 971)) & 0xffffffff
    x = ((x ^ (x >> 16))*2246822519) & 0xffffffff
    x ^= x >> 13
    r, pos = divmod(i, 32)
    seed = r // rows
    precise = pv and left
    bits = (x & 0x807fffff) | ((116+x%15) << 23)
    if kind == 0 and seed < 7:
        if left:
            z = dict(zip(MOTIFS[seed], (4096.,(1+r%4)/8192.,-4096.))).get(pos,0.)
            bits = u32(-z if r&4 else z)
        else:
            bits = u32((-1. if r&1 else 1.) * (1+(r%7)/128))
    if kind == 1:
        bits = u32((x%15-7)*.125)
    if kind == 3:
        # Force +4 and -4 on successive K16 blocks. PV uses normal endpoints.
        if not pv:
            e = -18 if left == (pos < 16) else 19
            bits = (bits & 0x807f0000) | ((127+e)<<23)
        elif left:
            bits = (0,0x80000000,0x33800000,0x3f7fffff,0x3f800000)[i%5]
        else:
            bits = (bits & 0x807f0000) | ((113 if pos < 16 else 142)<<23)
    if kind == 4 and ((left and not pv and r%rows == 0 and pos == 0)
                      or (not left and r%rows == rows-1 and pos == 15)):
        # BF16 A and B each need +4 at opposite panel corners. PV cannot shift B.
        bits = u32(2.**-18)
    return bits if precise else bits >> 16


def encode(words, fp32):
    return struct.pack("<"+str(len(words))+("I" if fp32 else "H"), *words)


@lru_cache(None)
def fixture(n, kind):
    if n not in (32,64,128) or type(kind) is not int or kind not in range(len(TESTS)):
        raise ValueError("unknown fixture")
    pv = n == 128
    a = [element(i,kind,True,16,pv) for i in range(8*16*32)]
    b = [element(i,kind,False,n,pv) for i in range(8*n*32)]
    def group(data, seed, length, step):
        return [data[i*32+step*16+j] for i in range(seed*length,(seed+1)*length) for j in range(16)]
    codes = []
    for step in (0,1):
        for seed in range(8):
            x = group(a,seed,16,step)
            w = group(b,seed,n,step)
            d = choose(x,w,pv)
            if d is not None:
                if not pv:
                    for v in set(x):
                        recode(v, d)
                for v in set(w):
                    recode(v, -d)
            codes.append(1 if d is None else 16+d)
    expected = ([1,16] if kind==4 else [20,12] if kind==3 and not pv else [16,16])
    if codes != [c for c in expected for _ in range(8)]:
        raise ValueError("route mismatch")
    return encode(a,pv)+encode(b,False), expected


@lru_cache(None)
def preconverted(n):
    mixed, path = fixture(n,2)
    if path != [16,16]:
        raise ValueError("warm data must be unshifted")
    offset = 8*16*32*4 if n == 128 else 0
    return mixed[:offset]+encode([recode(w,0) for w, in struct.iter_unpack("<H",mixed[offset:])],False)
