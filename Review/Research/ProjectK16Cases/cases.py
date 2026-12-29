"""Fixed synthetic K16 panels and a CPU-only prefix comparison."""
from functools import cache
from hashlib import sha256, shake_256
import json
import struct

SCHEDULE = (("layout",1), ("carry",3), ("cancel_a",2), ("cancel_b",2), ("ties",3),
            ("mixed_tail",3), ("qk",8), ("projection",320), ("down",1088))
PANEL = struct.Struct("<768H")
PREFIX = struct.Struct("<512f")
TAIL = ((16,32,16), (15,31,16), (11,17,13))
PIN = "62ea2af76d4ed817ad19fb5964f63e53d39c79407cee9f623c347a0b7f615ab4"


def bf(x):
    """Encode an exactly representable finite BF16, with no rounding policy needed."""
    raw = struct.pack("<f",x)
    bits, = struct.unpack("<I",raw)
    if bits & 65535 or bits & 0x7f800000 == 0x7f800000 or struct.unpack("<f",raw)[0]!=x:
        raise ValueError("inexact or nonfinite BF16 operand")
    return bits >> 16


def _layout():
    # Each A row selects one distinct K coordinate with a signed unit coefficient.
    a = [bf((-1)**r) if k == (5*r+3)%16 else 0 for r in range(16) for k in range(16)]
    b = [(((k//2+j//3)&1)<<15) | ((127-k//4)<<7) | ((k%4)<<5) | j
         for j in range(32) for k in range(16)]
    return PANEL.pack(*a,*b)


def _carry(p):
    # Every product and intermediate sum is a multiple of 2^-14, with magnitude < 1024.
    if p == 1:
        a = [bf((-1)**k * (r+1)/64) for r in range(16) for k in range(16)]
        b = [bf((-1.0)**k * j/256) for j in range(32) for k in range(16)]
    else:
        a = [bf((1 if p==0 else -1)*(r+1)) for r in range(16) for _ in range(16)]
        b = [bf((j+1)/16) for j in range(32) for _ in range(16)]
    return PANEL.pack(*a,*b)


def _cancel(p, side):
    # Transpose the operand roles on the common 16x16 block. Lane 0 is the
    # power-of-two witness. Lane 1 straddles a K16 boundary.
    def row(i, sensitive):
        if not sensitive:
            return [bf((-1)**(i%2) * 2.0**((i%5)-2 if i else 0))]*16
        x = [0.0]*16
        h = 2**26
        if i == 0:
            if p == 0:
                x[:4] = [h,1,-h,1]
        elif i == 1:
            if p == 0:
                x[-1] = h
            else:
                x[:2] = [-h,1]
        else:
            off = (i*5+p)%13
            large = (-1)**i * 2**(23+(i+p)%6)
            small = (-1)**p * 2.0**(-(i%4))
            x[off:off+4] = [large,small,-large,small]
        return list(map(bf,x))
    return PANEL.pack(*(w for left,count in ((True,16),(False,32))
                        for i in range(count) for w in row(i,left==side)))


def _ties(p):
    def a(r,k):
        if p == 0:
            return 1 if k == 0 else 2**-23 if k == 1 and r%2 else 0
        if p == 1:
            return (128+(0,1,-1,0)[(r//2)%4])*2**-31 if k < 2 else 0
        return -1 if k == 0 else 0
    return PANEL.pack(*(bf(a(r,k)) for r in range(16) for k in range(16)),
                      *(bf((-1)**(j%2)*2.0**(j//4)) for j in range(32) for _ in range(16)))


def _mixed(name, count):
    # A deterministic, local byte stream. Values are assembled directly as BF16.
    stream = shake_256(("K16-synthetic-v1/"+name).encode("ascii")).digest(1536*count)
    out = bytearray(len(stream))
    affine = [[bf((q-(6+g%4))*(1+g%3)*2.0**(-7-g%4)) for q in range(16)] for g in range(12)]
    lo,span = {"qk":(-5,6),"projection":(-8,10),"down":(-10,15),"mixed_tail":(-8,11)}[name]
    for p in range(count):
        m,n,width = TAIL[p] if name=="mixed_tail" else (16,32,16)
        words = []
        for i in range(768):
            j,k = divmod(i,16)
            pos = p*1536+2*i
            u,v = stream[pos],stream[pos+1]
            if k >= width or not (j<m or 16<=j<16+n):
                word = (i&1)<<15  # Include both signs of padded zero.
            elif name in ("projection","down") and j>=16:
                # Synthetic dyadic affine4 weights. Each column holds its parameters
                # for four adjacent panels. Only expanded BF16 travels over the ABI.
                group = (j-16)*17+(p//4)*11
                word = affine[group%12][u&15]
            else:
                word = ((u&128)<<8) | ((127+lo+v%span)<<7) | (u&127)
            words.append(word)
        PANEL.pack_into(out,p*1536,*words)
    return bytes(out)


def oracle(name):
    """Every exact FP32 prefix for the two controls. No presumed device order elsewhere."""
    if name not in dict(SCHEDULE):
        raise ValueError("unknown case")
    if name == "layout":
        def value(i,j):
            k = (5*i+3)%16
            sign = -1 if (i+k//2+j//3)%2 else 1
            return sign * (128+32*(k%4)+j) / (128 << (k//4))
        return PREFIX.pack(*(value(i,j) for i in range(16) for j in range(32)))
    if name == "carry":
        return b"".join(PREFIX.pack(*((i+1)*((j+1 if p!=2 else 0)+(j/1024 if p else 0))
                                     for i in range(16) for j in range(32))) for p in range(3))
    return None


def _input(name,count):
    if name=="layout":
        return _layout()
    if name in ("carry","ties"):
        return b"".join((_carry if name=="carry" else _ties)(p) for p in range(count))
    if name in ("cancel_a","cancel_b"):
        return b"".join(_cancel(p,name=="cancel_a") for p in range(count))
    return _mixed(name,count)


def _canonical(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def _describe(items):
    rows = []
    for (name,count),(measured,data) in zip(SCHEDULE,items,strict=True):
        if name!=measured or not 1<=count<=1088 or len(data)!=count*PANEL.size:
            raise ValueError("bad case layout")
        known = oracle(name)
        rows.append(dict(name=name,panels=count,k=count*16,input_bytes=len(data),
                         prefix_bytes=count*PREFIX.size,sha256=sha256(data).hexdigest(),
                         oracle_sha256=sha256(known).hexdigest() if known is not None else None))
    return dict(schema=1,panel_bytes=PANEL.size,prefix_bytes=PREFIX.size,
                abi="le-bf16-16x16-32x16-fp32-16x32",rows=rows)


@cache
def _suite():
    values = tuple((name,_input(name,count)) for name,count in SCHEDULE)
    if sha256(_canonical(_describe(values))).hexdigest()!=PIN:
        raise ValueError("changed K16 fixture suite")
    return values


def cases():
    return list(_suite())


def summary():
    return _describe(cases())


def _diff(a,b):
    n,first = 0,None
    if a!=b:
        for i,(x,y) in enumerate(zip(struct.iter_unpack("<I",a),struct.iter_unpack("<I",b),strict=True)):
            if x==y:
                continue
            n += 1
            if first is None:
                p,lane = divmod(i,512)
                first = dict(panel=p,k_consumed=(p+1)*16,row=lane//32,column=lane%32,
                             left_bits=f"{x[0]:08x}",right_bits=f"{y[0]:08x}")
    return dict(different=n,first=first)


def verify(name,left,right):
    """Compare two complete, finite LE FP32 prefix streams. Preserve signed zero."""
    ref = oracle(name)
    length = dict(SCHEDULE)[name]*PREFIX.size
    for x in (left,right):
        if type(x) is not bytes or len(x)!=length:
            raise ValueError("invalid prefix extent")
        if any(w&0x7f800000==0x7f800000 for w, in struct.iter_unpack("<I",x)):
            raise ValueError("nonfinite output")
    pair = _diff(left,right)
    controls = None if ref is None else dict(left=_diff(left,ref),right=_diff(right,ref))
    passed = pair["different"]==0 and (controls is None or controls["left"]["different"]==0)
    return dict(name=name,words=length//4,pair=pair,controls=controls,passed=passed)


if __name__=="__main__":
    print(_canonical(summary()).decode("ascii"),end="")
