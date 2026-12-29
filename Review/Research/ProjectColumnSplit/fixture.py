"""Deterministic dyadic affine4 cases. No physical arithmetic assumption."""
from hashlib import sha256
import json
import struct


def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def bf16(x):
    u, = struct.unpack("<I",struct.pack("<f",x))
    mag = u & 0x7fffffff
    if (0 < mag < 0x800000 or mag >= 0x7f800000):
        raise ValueError("unsupported float")
    y = (u+0x7fff+((u >> 16)&1)) >> 16
    if y & 0x7f80 == 0x7f80:
        raise ValueError("BF16 overflow")
    return y


def value(b):
    return struct.unpack("<f",struct.pack("<I",b<<16))[0]


def decode(word, scale, bias):
    """The high lane applies 1/16 to the scale and leaves the mask shifted."""
    e = scale >> 7 & 255
    if (e < 5 and scale & 0x7fff) or e > 249 or bf16(value(bias)) != bias:
        raise ValueError("coefficient range")
    s, b = value(scale),value(bias)
    out=[]
    for i in range(4):
        out += [bf16(f32(s*(word & 15))+b),bf16(f32((s/16)*(word & 240))+b)]
        word >>= 8
    return out


def fixture(live=11, *, corrupt=""):
    """Two real 64-wide affine groups, 32 consecutive suffix columns per role."""
    if live not in (11,12,15,16):
        raise ValueError("tail")
    k = 128
    def x(r,t):
        return ((11*r+7*t+3*t*r)%23 - 11) if r<live else 0
    def code(role,c,t):
        return (7*t + 3*c + role*9 + (t//8)*c + t//64) % 16
    def coeff(role,c,g):
        return ((1 if (role+c+g)&1 else -1)*(1+g), (role*11+c+7*g)%23 - 11)
    def ref(role,c,t):
        s,b = coeff(role,c,t//64)
        return s*code(role,c,t)+b

    a = [[bf16(x(r,2*i+h)) for r in range(16) for h in (0,1)] for i in range(k//2)]
    b = [[[None]*64 for _ in range(k//2)] for _ in range(2)]
    for role in range(2):
        for c in range(32):
            for w in range(k//8):
                bits = sum(code(role,c,w*8+j) << (4*j) for j in range(8))
                s,z = coeff(role,c,w//8)
                row = decode(bits,bf16(s),bf16(z))
                for h in range(4):
                    j = (h*2) ^ (corrupt=="nibble")
                    b[role][4*w+h][2*c:2*c+2] = row[j],row[j^1]
    tile = [[[0]*32 for _ in range(16)] for _ in range(2)]
    control = [[[0]*32 for _ in range(16)] for _ in range(2)]
    trace = bytearray()
    for p in range(k//16):
        # All products and all possible intermediate sums are integers below
        # 2^24 in magnitude, even under pair accumulation or cancellation.
        for role in range(2):
            right = b[role ^ (corrupt=="swap")]
            for r in range(16):
                for c in range(32):
                    y = tile[role][r][c] if corrupt!="reset" else 0
                    for i in range(p*8,p*8+8):
                        for d in (0,1):
                            y += int(value(a[i][2*r+d])) * int(value(right[i][2*c+d]))
                    tile[role][r][c] = y
                    control[role][r][c] += sum(x(r,t)*ref(role,c,t) for t in range(p*16,p*16+16))
                    if y != control[role][r][c]:
                        raise ValueError("wrong prefix")
                    trace += struct.pack("<f", y)
    compact = b"".join(struct.pack("<H",bf16(y)) for product in tile
                       for row in product[:live] for y in row)
    return dict(live=live,prefix_words=len(trace)//4,compact_bytes=len(compact),
                fp32_sha256=sha256(trace).hexdigest(),bf16_sha256=sha256(compact).hexdigest())


def main():
    return [fixture(m) for m in (16,15,12,11)]


if __name__=="__main__":
    print(json.dumps(main(),sort_keys=True))
