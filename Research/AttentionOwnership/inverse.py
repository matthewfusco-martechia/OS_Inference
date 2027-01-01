"""Offline gather/scatter inverse for a supplied full layout53 descriptor trace."""
from hashlib import sha256
from pathlib import Path
from struct import unpack_from, pack_into, pack
from collections import Counter
import runpy

ROOT=Path(__file__).resolve().parents[2]
SHAPES=((16,16),(32,16),(32,16))*2+((16,16),(16,32),(32,16))
def need(ok,msg):
    if not ok: raise ValueError(msg)

def owner(x,y):
    # Reverse the registered fragment's legacy storage rule.
    return ((x>>2&1)|(y&3)<<1|(x>>3&1)<<3|(y>>2&1)<<4,
            (x&3)|(y>>3&1)<<2|((x|y)>>4)<<3)

def inverse(blob):
    """Return each strict plane as (required cell per hardware slot, hardware slot per cell).
    Cells are row-major logical offsets. Slots are lane-major indices.
    """
    need(type(blob) is bytes and len(blob)==299520,'wire extent')
    planes=[]
    for tag,(w,h) in enumerate(SHAPES):
        size=w*h
        n=size//32
        take=[None]*size
        put=[None]*size
        for lane in range(32):
            start=(32*tag+lane)*1040
            t,l,rank,cap=unpack_from('<4I',blob,start)
            need((t,l,rank)==(tag,lane,2) and n<=cap<=64,'header')
            for i in range(64):
                ordinal,state,x,y=unpack_from('<4I',blob,start+16*(1+i))
                need(ordinal==i and state==(1 if i<n else 0 if i<cap else 2),'slot set')
                if i>=n:
                    need(x==y==0xffffffff,'invalid')
                    continue
                need(x<w and y<h,'coordinate bounds')
                cell=y*w+x
                slot=lane*n+i
                need(put[cell] is None,'duplicate')
                take[slot]=cell
                put[cell]=slot
                if tag not in (3,4,5):
                    need((lane,i)==owner(x,y),'outside strict scope')
        need(sorted(take)==list(range(size)) and sorted(put)==list(range(size)),'coverage')
        planes.append((tuple(take),tuple(put)))
    return planes[3:6]

def moves(plane,w,reverse=False):
    # Each destination lane requires a set of source slots. Count remote edge demand.
    take,_=plane
    n=len(take)//32
    pairs=[]
    for slot,cell in enumerate(take):
        legacy=owner(cell%w,cell//w)
        hw=divmod(slot,n)
        pairs.append((hw,legacy) if reverse else (legacy,hw))
    need(len(set(s for s,d in pairs))==len(set(d for s,d in pairs))==len(take),'ownership')
    remote=[(s,d) for s,d in pairs if s[0]!=d[0]]
    source=Counter(s[0] for s,d in remote)
    target=Counter(d[0] for s,d in remote)
    # Independent vector shuffle for each nonlocal source-slot/destination-slot pair.
    # One result per receiving lane per pair, extra select work if several pairs.
    return dict(local_reorder=sum(s!=d and s[0]==d[0] for s,d in pairs),remote=len(remote),
                min_scalar_rounds=max([0,*source.values(),*target.values()]),
                pair_shuffle_bound=len({(s[1],d[1]) for s,d in remote}))

def cost(planes):
    groups=sum((64*(i+1)+start)//32 for start in (0,2048) for i in range(32))*40*2
    blocks=groups*4
    a,b,c=planes
    routes=[moves(a,16),moves(b,32),moves(c,32),moves(c,32,True)]
    def count(key):
        return blocks*sum(t[key]*uses for t,uses in zip(routes,(2,8,4,4)))
    return dict(sg_blocks=blocks,pv_calls=8*blocks,base_v_bytes=8*blocks*1024,
                routes=routes,shuffles_lower=count('min_scalar_rounds'),
                shuffles_pair_bound=count('pair_shuffle_bound'))

def reference():
    p=ROOT/'Research/AttentionFragments/independent.py'
    need(sha256(p.read_bytes()).hexdigest()=='f12c81051b6608e640d1ba8705b09f93e54075b52ab842aed1292b4d93e39477','public oracle')
    wire=runpy.run_path(str(p))['stimulus']()
    need(sha256(wire).hexdigest()=='beaa80163302482afecb4587b429e562bf2650978afb54bdb3f94a938ca94ec8','input')
    gold=runpy.run_path(str(p))['expected']()
    need(sha256(gold).hexdigest()=='cc3a4926458510613a3441485730a54861b9a731a9ff276b85ac51798231896b','oracle')
    return wire,gold

def score(blob):
    planes=inverse(blob)
    (a,ai),(b,bi),(c,ci)=planes
    wire,gold=reference()
    # Simulate legacy slots -> corrected hardware slots -> logical arithmetic.
    # Keep C in cooperative ownership between both panels, then return to legacy.
    def stage(values,take,w):
        slots=[None]*len(values)
        for t,v in enumerate(values):
            lane,i=owner(t%w,t//w)
            slots[lane*(len(values)//32)+i]=v
        def get(t):
            lane,i=owner(t%w,t//w)
            return slots[lane*(len(values)//32)+i]
        return [get(t) for t in take]
    fp=bf=0
    for j,h in enumerate((0,4,5,39)):
        p=[int(x*8192) for x in unpack_from('<2048f',wire,786432+j*8192)]
        v=[]
        for key in range(32):
            words=unpack_from('<128H',wire,720896+256*(key*8+h//5))
            v.extend(int(unpack_from('<f',pack('<I',x<<16))[0]*32) for x in words)
        for row in range(0,64,16):
            for col in range(0,128,32):
                acc=stage([0]*512,c,32)
                for panel in (0,1):
                    left=stage([p[(row+i)*32+panel*16+k] for i in range(16) for k in range(16)],a,16)
                    right=stage([v[(panel*16+k)*128+col+x] for k in range(16) for x in range(32)],b,32)
                    for slot,t in enumerate(c):
                        r,x=divmod(t,32)
                        acc[slot]+=sum(left[ai[16*r+k]]*right[bi[32*k+x]] for k in range(16))
                    for t,slot in enumerate(ci):
                        r,x=divmod(t,32)
                        bits=pack('<f',acc[slot]/262144)
                        off=j*131072+65536+32768*panel+512*(r+row)+4*(col+x)
                        need(bits==gold[off:off+4],'carry')
                        fp+=1
                        if panel:
                            u=unpack_from('<I',bits)[0]
                            cast=(u+32767+((u>>16)&1))>>16
                            off=524288+256*((row+r)*40+h)+2*(col+x)
                            need(cast==unpack_from('<H',gold,off)[0],'cast')
                            bf+=1
    return dict(prefix=fp,final=bf,cost=cost(planes))
