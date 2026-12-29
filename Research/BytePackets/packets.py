"""CPU-only exact panel representation and a necessary shared-lane test.
No reader, device path, operator timing, input files or authority.
"""
from fractions import Fraction
from itertools import combinations
from math import gcd, lcm
from struct import Struct
from typing import NamedTuple


ABI = Struct("<768H")
CARRY = Struct("<512f")
ALL = tuple(range(16))
PAIRS = tuple(combinations(ALL,2))


def require(value,why):
    if not value:
        raise ValueError(why)


def check_panel(data):
    require(type(data) is bytes and len(data)==ABI.size,"one K16 panel required")
    words=ABI.unpack(data)
    require(all((w&0x7fff)<0x7f80 for w in words),"nonfinite BF16")
    return words


def decoded(w):
    # Exact BF16 in units of 2^-133. Preserve the sign separately in the byte.
    e=(w>>7)&255
    m=((128 if e else 0)+(w&127))<<max(0,e-1)
    return Fraction(-m if w&32768 else m,1<<133)


class Packet(NamedTuple):
    lanes:tuple
    shifts:tuple
    scales:tuple
    # 48 rows × len(lanes), row-major sign-magnitude bytes including -0.
    coefficients:bytes
    # Remaining exact BF16 operands in the original row and K order.
    ordinary:bytes


def pack(data,lanes=ALL,shifts=(0,)*16):
    """Construct a reversible signed-byte packet or refuse.

    Positive row and column scales are independent. Power-of-two K
    factors multiply X and divide W. Unsupported coefficients go to stock.
    """
    words=check_panel(data)
    require(type(lanes) is tuple and lanes and all(type(k) is int and 0<=k<16 for k in lanes)
            and lanes==tuple(sorted(set(lanes))),"invalid lane list")
    require(type(shifts) is tuple and len(shifts)==16 and
            all(type(s) is int and -255<=s<=255 for s in shifts),"invalid shifts")
    integer,ordinary,scales=[],bytearray(),[]
    for i in range(48):
        row=words[16*i:16*i+16]
        sign=-1 if i<16 else 1
        vals=[decoded(row[k])*Fraction(2)**(sign*shifts[k]) for k in lanes]
        d=lcm(*(x.denominator for x in vals))
        nums=[int(x*d) for x in vals]
        g=gcd(*nums) or 1
        scales.append(Fraction(g,d))
        for x,k in zip(nums,lanes,strict=True):
            require(abs(x//g)<=127,"not representable by this signed byte packet")
            integer.append(abs(x//g)|((row[k]>>15)<<7))
        for k,w in enumerate(row):
            if k not in lanes:
                ordinary.extend(w.to_bytes(2,"little"))
    return Packet(lanes,shifts,tuple(scales),bytes(integer),bytes(ordinary))


def rows(packet):
    return [tuple(-(x&127) if x>=128 else x for x in packet.coefficients[i:i+len(packet.lanes)])
            for i in range(0,len(packet.coefficients),len(packet.lanes))]


def verify(data,p):
    """Check the compact payload against the original tile, without float rounding."""
    words=check_panel(data)
    require(type(p) is Packet and p==pack(data,p.lanes,p.shifts),"noncanonical packet")
    exc=iter(Struct("<H").iter_unpack(p.ordinary))
    for r,row in enumerate(rows(p)):
        for k in ALL:
            target=words[r*16+k]
            if k in p.lanes:
                shift=p.shifts[k] if r<16 else -p.shifts[k]
                val=row[p.lanes.index(k)]*p.scales[r]*Fraction(2)**shift
                bit=p.coefficients[r*len(p.lanes)+p.lanes.index(k)]>>7
                require(bit==target>>15 and val==decoded(target),"lossy product operand")
            else:
                require(next(exc)[0]==target,"changed exception")
    require(next(exc,None) is None,"trailing exception")
    return True


def merge_probe(data,packets,carry=None):
    """Diagnostic only. Integer dot, exact rescale and one late merge.

    A counterexample excludes this from candidate dispatch even if a
    byte backend supplied these exact separate contractions for free.
    """
    require(sorted(k for p in packets for k in p.lanes)==list(ALL),"hole or overlap")
    if carry is not None:
        require(type(carry) is bytes and len(carry)==CARRY.size and all(
            w!=0x80000000 and (w&0x7fffffff)<0x7f800000
            for w in Struct("<512I").unpack(carry)),"unsafe carry")
    prev=([Fraction(0)]*512 if carry is None else [Fraction(z) for z in CARRY.unpack(carry)])
    for p in packets:
        verify(data,p)
        m=rows(p)
        for i,a in enumerate(m[:16]):
            for j,b in enumerate(m[16:]):
                dot=sum(x*y for x,y in zip(a,b,strict=True))
                prev[32*i+j]+=p.scales[i]*p.scales[16+j]*dot
    # Only fixtures with exactly representable results are supported.
    raw=CARRY.pack(*prev)
    require(all(x==y for x,y in zip(prev,CARRY.unpack(raw),strict=True)),"rounding required")
    return raw


def product_table():
    table=bytearray(255*255+1)
    for x in range(1,256):
        for y in range(x,256):
            table[x*y]=1
    return bytes(table)


PRODUCT=product_table()


def clique(graph):
    """Maximum clique size in an undirected bit-mask graph of at most 16 vertices."""
    best=0
    def visit(bits,size):
        nonlocal best
        if size>best:
            best=size
        while bits and size+bits.bit_count()>best:
            b=bits&-bits
            bits^=b
            visit(bits&graph[b.bit_length()-1],size+1)
    visit((1<<len(graph))-1,0)
    return best


def row_support(a,b):
    """Rows compatible with two K lanes and any nonzero real K rescalings.

    Cross ratio p = A[i,k]A[j,h]/(A[i,h]A[j,k]) cancels both scales.
    Each reduced magnitude must factor into two numbers in [1,255].
    A zero gives no constraint. Always err in favor of the hypothetical core.
    """
    graph=[0]*len(a)
    for i,j in combinations(range(len(a)),2):
        x,y=a[i]*b[j],b[i]*a[j]
        if x and y:
            g=gcd(x,y)
            u,v=x//g,y//g
            if u>=65026 or v>=65026 or not PRODUCT[u] or not PRODUCT[v]:
                continue
        graph[i]|=1<<j
        graph[j]|=1<<i
    return clique(graph)


def lane_caps(data):
    """Upper bounds for a whole 16-row tile and any eight of these rows."""
    words=check_panel(data)[:256]
    # Common positive units for exact integer products and gcds.
    exp=[max(1,(w>>7)&255) for w in words]
    lo=min(exp)
    x=[((128 if w&0x7f80 else 0)+(w&127))<<(e-lo) for w,e in zip(words,exp)]
    columns=[x[i::16] for i in ALL]
    full,half=[0]*16,[0]*16
    for i,j in PAIRS:
        n=row_support(columns[i],columns[j])
        if n>=8:
            half[i]|=1<<j
            half[j]|=1<<i
        if n==16:
            full[i]|=1<<j
            full[j]|=1<<i
    # Different edges may need different rows and different scales. No
    # feasibility follows from a surviving clique, even of size 16.
    return clique(full),clique(half)
