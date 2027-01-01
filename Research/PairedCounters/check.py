"""Exact, bounded synthetic data and raw counter classification only."""
import struct
from hashlib import sha256
N=2048*5120
def need(v,msg):
    if not v:raise ValueError(msg)
def repeat_hash(word,n):
    h=sha256()
    unit=struct.pack('<H',word)
    chunk=unit*4096
    for _ in range(n//4096):h.update(chunk)
    h.update(unit*(n%4096))
    return h.hexdigest()
def oracle():
    # Independent construction via byte lookup and little-endian packed nibble offsets.
    def lut(mag):
        return [b''.join(struct.pack('<H',mag|((u>>k&1)<<15)) for k in range(8)) for u in range(256)]
    src,dst=sha256(),sha256()
    x,y=lut(0x4000),lut(0x3f80)
    for i in range(N//256):
        group=sha256(struct.pack('<II',0x184ed9,i)).digest()
        src.update(b''.join(map(x.__getitem__,group)))
        dst.update(b''.join(map(y.__getitem__,group)))
    code=sha256()
    for i in range(5120):
        row=bytearray(2560)
        row[i//2]=16 if i%2 else 1
        code.update(row)
    fixed=sha256((src.hexdigest()+code.hexdigest()+repeat_hash(0x3f80,409600)+
                  repeat_hash(0,409600)).encode()).hexdigest()
    a,b,c,d=[repeat_hash(x,N) for x in (0x7fc1,0xffc2,0x7fc3,0xffc4)]
    z=dst.hexdigest()
    return ''.join((fixed,a,b,c,d,z,b,z,z,c,d,z,z,z,z)).encode()
def classify(wire):
    need(type(wire) is bytes and len(wire)==1120,'wire')
    need(wire[160:]==PROOF,'planes')
    v=struct.unpack_from('<20Q',wire)
    need(all(0<k<2**64-1 for k in v),'sentinel')
    prev_cpu=prev_gpu=0
    for command in (v[:6],v[6:12],v[12:]):
        c0,g0=command[:2]
        c1,g1=command[-2:]
        need(prev_cpu<c0<c1 and prev_gpu<g0<g1,'ordering control')
        for j in range(2,len(command)-2,2):
            need(g0<=command[j]<command[j+1]<=g1,'bracket')
        prev_cpu,prev_gpu=c1,g1
    a,b,c,d=v[14:18]
    need(a<=c and b<=d,'inverted stage order')
    if c<b:result='intersection_with_exact_consumer'
    elif b==c:result='touch_only'
    else:result='no_intersection_observed'
    return dict(observation=result,ordered_gap_ticks=v[8]-v[3],adjacent_gap_ticks=c-b,
                service_eligible=False,arithmetic_credit=False,timing_credit=False,
                simultaneous_issue_proven=False)
PROOF=(
    b'88880679b391dd3f46aba29abbaa5e530366c264f48fb48ec653c9ca4dee35f4'
    b'8a845e64499196659665ea75d140ff5ee73ea1a2a1c2e78b2bfe85a356a43acb'
    b'33029ba70c6f41ca2dd0bdcad1ac915ed320c0758863e23d3fe9e55d6b68c803'
    b'7f48f161cddcb5d0b434f329e3c2f3c046e991c9e07233c7a27793774da7ae41'
    b'd081efd5666ea818a9324cc47c22630080c460d02ffa104b2ac45fa437025048'
    b'6154f58e4f9b569dcf02a183dc62b6d7f7b48faf7763473904957deee14b5062'
    b'33029ba70c6f41ca2dd0bdcad1ac915ed320c0758863e23d3fe9e55d6b68c803'
    b'6154f58e4f9b569dcf02a183dc62b6d7f7b48faf7763473904957deee14b5062'
    b'6154f58e4f9b569dcf02a183dc62b6d7f7b48faf7763473904957deee14b5062'
    b'7f48f161cddcb5d0b434f329e3c2f3c046e991c9e07233c7a27793774da7ae41'
    b'd081efd5666ea818a9324cc47c22630080c460d02ffa104b2ac45fa437025048'
    b'6154f58e4f9b569dcf02a183dc62b6d7f7b48faf7763473904957deee14b5062'
    b'6154f58e4f9b569dcf02a183dc62b6d7f7b48faf7763473904957deee14b5062'
    b'6154f58e4f9b569dcf02a183dc62b6d7f7b48faf7763473904957deee14b5062'
    b'6154f58e4f9b569dcf02a183dc62b6d7f7b48faf7763473904957deee14b5062'
)
