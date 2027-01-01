"""Scalar checks for the specific captured 16 x 32 x 16 PV descriptors."""
import runpy
from hashlib import sha256
from pathlib import Path
from struct import iter_unpack, pack, unpack

ROOT = Path(__file__).resolve().parent.parent
PIN = '25d6969ab5b3b55724fc5849008cfecc0695883db0c9ee43b31cd03eef3c5067'


def need(test, why):
    if not test:
        raise ValueError(why)


def decode(blob):
    need(type(blob) is bytes and len(blob)==299520 and sha256(blob).hexdigest()==PIN,'capture')
    stream=iter_unpack('<4I',blob)
    out=[]
    for tag in range(9):
        width,height = (16,16) if tag%3==0 else ((16,32) if tag==7 else (32,16))
        count=width*height//32
        table={}
        for lane in range(32):
            need(next(stream)==(tag,lane,2,count),'header')
            for i in range(64):
                j,valid,x,y=next(stream)
                need(i==j,'ordinal')
                if i<count:
                    need(valid==1 and x<width and y<height,'cell')
                    table[lane,i]=x,y
                else:
                    need((valid,x,y)==(2,0xffffffff,0xffffffff),'padding')
        need(len(set(table.values()))==width*height,'bijection')
        out.append(table)
    return out


def capture():
    path=ROOT/'AttentionOwnership/replay.py'
    need(sha256(path.read_bytes()).hexdigest()=='db87683f4dd2c793a5807c543b9c66c0726d09036a069d8384629a060eee0f89','wire source')
    return decode(runpy.run_path(str(path))['wire']())


def legacy(l,j):
    return (4*(l&1)+(l&8)+(j&3), ((l>>1)&3)+((l>>2)&4)+(j&4)*2)


def p_source(l,j):
    return ((l&22)|((l>>3)&1)|((j&2)<<2), (j&5)|((l&1)<<1))


def bc(l,j):
    return ((j&1)+2*(l&1)+((l&8)>>1)+4*(j&6),legacy(l,0)[1]+(j&8))


def scale(l,j):
    return j>>3


def validate(maps, a=p_source, b=bc, c=bc, row=scale):
    # Each operand is checked at its exact original coordinate. A shared K
    # permutation in A and B is illegal even if all real-valued sums coincide.
    for lane in range(32):
        for slot in range(8):
            key=lane,slot
            need(maps[0][key]==maps[8][key]==legacy(*key),'legacy tile')
            for half in (0,1):
                x,y=maps[8][lane,8*half+slot]
                need((x-16*half,y)==legacy(*key),'QK source')
            need(maps[0][a(*key)]==maps[3][key],'strict A')
        for slot in range(16):
            key=lane,slot
            need(b(*key)==maps[4][key],'strict B')
            need(c(*key)==maps[5][key],'strict C')
            need(row(*key) in (0,1) and legacy(lane,4*row(*key))[1]==maps[5][key][1],'scale')
    return tuple(sum(maps[t][k]!=v for k,v in maps[t+3].items()) for t in range(3))


def shuffle(src):
    """Emulate two simultaneous vector gathers on 32 lanes. No FP operations."""
    a,b=[],[]
    for lane in range(32):
        low=tuple(src[lane,i] for i in (0,1,4,5))
        high=tuple(src[lane,i] for i in (2,3,6,7))
        a.append(high if lane&8 else low)
        b.append(low if lane&8 else high)
    out={}
    for lane in range(32):
        origin=(lane&22)|((lane&8)>>3)|((lane&1)<<3)
        u,v=a[origin],b[origin^8]
        if lane&1:
            u,v=v,u
        for i,value in enumerate(u[:2]+v[:2]+u[2:]+v[2:]):
            out[lane,i]=value
    return out


def scalar(maps, keys, queries):
    """Compare exact small integer PV tags with two carry scales and a masked tail."""
    validate(maps)
    need(16<keys<=32 and 0<queries<=16,'shape')
    out={}
    for panel in range(0,128,32):
        carry={key:0 for key in maps[5]}
        for block in (0,16):
            def prob(x,y):
                return ((block+x+3*y)%7 if block+x<keys and y<queries else 0)
            def value(x,y):
                return ((panel+x+5*(y+block))%17-8 if y+block<keys else 0)
            p=shuffle({key:prob(*xy) for key,xy in maps[0].items()})
            aa={xy:p[key] for key,xy in maps[3].items()}
            bb={xy:value(*bc(*key)) for key,xy in maps[4].items()}
            for key,(x,y) in maps[5].items():
                factor=legacy(key[0],4*scale(*key))[1]+1
                carry[key]=carry[key]*factor+sum(aa[k,y]*bb[x,k] for k in range(16))
        for key,s in carry.items():
            x,y=bc(*key)
            if y<queries:
                out[panel+x,y]=s*(17-legacy(key[0],4*scale(*key))[1])
    ref={(x,y):sum(((k+3*y)%7)*((x+5*k)%17-8)*(y+1 if k<16 else 1)
                   for k in range(keys))*(17-y)
         for y in range(queries) for x in range(128)}
    need(out==ref,'scalar')
    return len(ref)


def sensitive(order):
    # An independent binary32 example. Inputs fit BF16 exactly. No claim on
    # the native reduction tree. This is a witness against K relabeling.
    s=0.0
    v=[1.0,2**-24,-1.0]+[0.0]*13
    for k in order:
        s=unpack('<f',pack('<f',s+v[k]))[0]
    return s
