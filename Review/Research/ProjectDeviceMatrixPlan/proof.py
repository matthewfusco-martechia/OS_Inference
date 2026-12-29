"""Portable counterexample, launch geometry and ordered-prefix oracle."""
from hashlib import sha256
from itertools import product
import struct


def byte_veto():
    # Eighths of 1/256. Scale = BF16(-1/15), bias = +1.
    def dequant(i):
        x = 2048 - i*137
        shift = max(0,abs(x).bit_length()-8)
        return round(x/(1<<shift)) << shift
    x,y = dequant(1),dequant(15)
    signs = ((1,1),(1,-1))
    unsigned = any(all(signs[r][k]*a[k]*b[r]>0 for r in range(2) for k in range(2))
                   for a in product((-1,1),repeat=2) for b in product((-1,1),repeat=2))
    return dict(numerators=[x,y],denominator=2048,odd=x//(x & -x),
                signed_possible=(x//(x & -x)<=127),unsigned_possible=unsigned)


def basis():
    # MPP outputs at three consecutive depths. In the integer case each
    # logical RHS row has exactly one nonzero per step and rounds exactly.
    h = sha256()
    result = [0]*4096
    for step in range(3):
        for r,c in product(range(64), repeat=2):
            k = 64*step + (17*c+step+3)%64
            a = (13*r + 17*k + r*k%23)%31 + 1
            result[64*r+c] += a*(c+1)*(step+1)
        h.update(struct.pack("<4096f", *result))
    return h.hexdigest()


def tile_rows(m):
    if type(m) is not int or m not in (2043,2044,2047,2048):
        raise ValueError("unregistered width")
    for first in range(0,m,64):
        base = min(first,m-64)
        yield base,tuple(range(first-base,64))


def volume(n):
    if type(n) is not int or n not in (8192,32704):
        raise ValueError("unregistered input length")
    chunks = 4 if n==8192 else 16
    # (K,N) multiplied by 39 packed layers, all 32 tiles of each chunk.
    # Long gate/up form one tile per 32 channel pairs.
    roles = [(5120,17408)]*2+[(17408,5120)]+[(5120,5120)]*2+[(5120,1024)]*2
    weights = sum(k*w for k,w in roles)
    work = weights*32*39*chunks//4096
    return dict(issued_panels=work,k16_group_calls=32*work,panel_collectives=work,
                nominal_padded_ops=2*work*64**3,useful_ops=2*39*(n-1)*weights,
                extra_shared_fences=(0 if n==8192 else 32*39*chunks*17408//32),
                shared_bytes_per_group=2*64*72*2)
