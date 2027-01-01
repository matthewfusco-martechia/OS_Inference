"""Single disabled M2048 down source. No build, host, or dispatch."""
from pathlib import Path
from hashlib import sha256
import runpy

D=Path(__file__).resolve().parent
P=D.parents[1]
FLAGS=('-std=metal4.0','-fno-fast-math','-mmacosx-version-min=26.2')
REFERENCE='cc1e2062cdc18272974f6470f3ce9cb6decb481cd655f248d65b2638ccbc8dca'
SOURCE='369a7ae55dccc17b343dd7fce91fea45edd1a59a6b9793df076b0e4e57c6a27c'
K=17408
N=5120

def need(value,label):
    if not value:raise ValueError(label)
def sha(b):return sha256(b).hexdigest()
def pinned(p,digest):
    data=p.read_bytes()
    need(p.resolve(strict=True)==p and sha(data)==digest,p.name)
    return data
def traffic():
    p=D/'traffic.py'
    pinned(p,'f440023f1c8abbbcd155d5c5b23555ca6f86e09844d2487c416d984ecd31bed9')
    return runpy.run_path(str(p))

def material():
    control=P/'Research/RelayRoles/control.py'
    pinned(control,'f440d174ec294b07b3dcd565e1a8f95402f68f628fe661575c6a9dab826e1d6c')
    ref=runpy.run_path(str(control))['source']().encode()
    need(sha(ref)==REFERENCE,'reference')
    w=traffic()
    w['check_map'](w['ownership']())
    abi=pinned(P/'Research/RelayService/emit.py','ec6f1d088cd20f16ff4ff363412e0dbd2c8917aa64f74407e80b45d09f3f6200')
    pinned(P/'Research/RelayService/service.mm','a2ef7d220bc0f12be39976f431e228ac824cfb6f407709b2f1af499cfacc638f')
    pinned(P/'Review/Research/ProjectPalette/loader.metal','1f8cd681b666820e88640fd21e0b128304a3075506289cefc104406afe9b2bc7')
    pinned(P/'Review/scripts/first_read/m5_packed_source.py','3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d')
    body=pinned(D/'down.metal.in','3a19b2d5ce4c5d430bd717d19bca377fed3e5940100cabffebc4ef3136ab1fda')
    signature=abi[abi.index(b'kernel void @NAME'):abi.index(b'uint3 tid')].replace(b'@NAME',b'cooperative_down')
    need(signature in body,'service ABI')
    result=ref.split(b'kernel void reference')[0]+body
    need(sha(result)==SOURCE and result.count(b'kernel void ')==1,'source')
    return result

def geometry(shape,width=32,threads=32):
    need(type(shape) is tuple and all(type(q) is int for q in (*shape,width,threads)) and
         shape==(2048,N,K,0) and (width,threads)==(32,32),'M2048 down only')
    return (80,32,1),(32,1,1)

def swizzle(x,y):
    ix=x+80*(y&3)
    return ix//4,(y&~3)+(ix&3)

def base_row(m,y):
    need(m in (2048,2047,2044,2043) and 0<=y<32,'model bounds')
    return min(64*y,m-64)

def lane_rc(l):
    return ((l>>2)&4)|((l>>1)&3),(((l>>2)&2)|(l&1))*4

def certificate():
    """Trace the last M2048 tile and last K64 to 247's independent inverse."""
    w=traffic()
    coords=w['ownership']()
    events=w['trace'](coords,2048,'down')
    # Keep 247's naive comparator streams only. Reconstruct all candidate streams.
    candidate={a:[] for a in ('x','store','code','meta')}
    k=K-64;panel=N-64;base=2048-64
    for l in range(32):
        row,col=lane_rc(l)
        side=l&1;word8=l>>3&1
        for h in range(2):
            n=panel+32*h+row+8*side+16*word8
            users=tuple(d for d in range(32) if any((d&22)|(j&1)|((j>>1)*8)==l for j in range(4)))
            candidate['meta'].append((l,('down',n*(K//64)+k//64),users))
        for t in range(0,64,16):
            for p in range(4):
                n=panel+16*p+row+8*side
                candidate['code'].append((l,('down',n*(K//8)+(k+t)//8+word8),tuple(sorted((l,l^1)))))
            for s in range(4):
                for i in range(8):
                    addr=(base+16*s+row+8*(i>>2))*K+k+t+col+(i&3)
                    candidate['x'].append((l,addr,(l,)))
        for s in range(4):
            for p in range(4):
                for i in range(8):
                    r=base+16*s+row+8*(i>>2)
                    candidate['store'].append((l,r*N+panel+16*p+col+(i&3),(l,)))
    for key,items in candidate.items():
        need(sorted(items)==sorted(events[key]),key)
    return w['verify'](coords,2048,'down',dict(events,**candidate))
