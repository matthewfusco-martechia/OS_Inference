"""Pure synthetic fixture reconstruction. No execution or device interface."""
from pathlib import Path
from hashlib import sha256
from struct import unpack_from, pack, pack_into
import runpy

HERE = Path(__file__).resolve().parent
INPUT = 'beaa80163302482afecb4587b429e562bf2650978afb54bdb3f94a938ca94ec8'
RELAXED = '67884d2f25a452e2d9fac6ad77a171adc40e11a0d2f3bb2815d4ada6206e5a21'
STRICT = '16453f7ea3e577d5a54afacfa83a0e55df94f7e19f48de715aba695d400382e9'
LAYOUT = 'ff62d302c0906ca42702564f02bb300ad6a7bd1812ffe93bf0af29f238d8df48'
HEADS = (0,4,5,39)

def sha(b): return sha256(b).hexdigest()
def need(ok, message):
    if not ok: raise ValueError(message)

def wire_maps(data):
    """Each map sends stored helper coordinates to reported logical coordinates."""
    path=HERE/'layout.py'
    need(sha(path.read_bytes())==LAYOUT,'decoder')
    lib=runpy.run_path(str(path))
    need(lib['inspect'](data)['complete'],'non-bijective geometry')
    maps=[]
    for tag in range(9):
        m={}
        for l in range(32):
            for i in range(64):
                _,state,x,y=unpack_from('<4I',data,((tag*32+l)*65+i+1)*16)
                cell=lib['legacy'](tag,l,i)
                need((cell is not None)==(state==1),'valid slots differ')
                if state==1: m[cell]=(x,y)
        maps.append(m)
    return maps

def terms(maps=None,strict=True):
    """Ordered by stored C row and column, each entry is 16 (A offset,B offset) pairs."""
    if maps is None:
        if not strict:
            return [tuple((r*16+k,k*32+c) for k in range(16)) for r in range(16) for c in range(32)]
        # Inferred contraction. No identification of the internal K numbering.
        return [tuple(((r%8+8*(c//16))*16+k,
                       (r//8*8+2*(k//4)+k%2)*32+c%16+8*(k&2)) for k in range(16))
                for r in range(16) for c in range(32)]
    t=3 if strict else 0
    a,b,c=maps[t:t+3]
    ai={xy:r*16+x for (x,r),xy in a.items()}
    bi={xy:r*32+x for (x,r),xy in b.items()}
    return [tuple(sorted((ai[k,y],bi[x,k]) for k in range(16)))
            for r in range(16) for j in range(32) for x,y in (c[j,r],)]

def bf(x):
    return round(unpack_from('<I',pack('<f',x))[0]/65536)

def predict(wire,maps=None,strict=True):
    need(sha(wire)==INPUT,'synthetic input')
    if maps is not None:
        need(all(x==y for m in maps[6:] for x,y in m.items()),'QK layout changed')
    pairs=terms(maps,strict)
    def dense(off,i):
        return [unpack_from('<f',pack('<I',x<<16))[0]
                for x in unpack_from('<128H',wire,off+256*i)]
    out=bytearray()
    bfout=bytearray(b'\xff'*655360)
    for j,h in enumerate(HEADS):
        # Direct QK dot reference, computed independently of the PV hypothesis.
        q=[dense(0,i*40+h) for i in range(64)]
        key=[dense(655360,i*8+h//5) for i in range(32)]
        qk=[0.0]*2048
        for d in range(0,128,16):
            key16=[x[d:d+16] for x in key]
            for i,row in enumerate(q):
                sub=row[d:d+16]
                for t,v in enumerate(key16):
                    qk[32*i+t]+=sum(map(float.__mul__,sub,v))
            out.extend(pack('<2048f',*qk))
        # Every product below is an exact multiple of 2^-18 with |integer| < 2^24.
        v=[[int(y*32) for y in dense(720896,i*8+h//5)] for i in range(32)]
        p=[int(x*8192) for x in unpack_from('<2048f',wire,786432+8192*j)]
        if not strict:
            p=[(x>>s)<<s for x in p for s in (max(0,x.bit_length()-11),)]
        carry=[0]*8192
        for panel in (0,16):
            for r in range(0,64,16):
                a=[p[32*y+panel+k] for y in range(r,r+16) for k in range(16)]
                for c in range(0,128,32):
                    b=[v[panel+k][x] for k in range(16) for x in range(c,c+32)]
                    for i,products in enumerate(pairs):
                        pos=128*(r+i//32)+c+i%32
                        carry[pos]+=sum(a[m]*b[n] for m,n in products)
            out.extend(pack('<8192f',*(x/262144 for x in carry)))
        for r in range(64):
            pack_into('<128H',bfout,(40*r+h)*256,*(bf(x/262144) for x in carry[128*r:128*r+128]))
    return bytes(out+bfout)

def reconstruct(strict):
    """Recreate the prior digest from public synthetic values and a contraction hypothesis."""
    module=HERE.parent/'AttentionFragments/attention40.py'
    need(sha(module.read_bytes())=='bf992b3d10e8339e2fac076700c67f5b7a13d0f2a75d6255e5af1119dcda815e','public stimulus')
    wire,_=runpy.run_path(str(module))['fixture']()
    raw=predict(wire,None,strict)
    need(sha(raw)==(STRICT if strict else RELAXED),'prior synthetic capture digest')
    return wire,raw
