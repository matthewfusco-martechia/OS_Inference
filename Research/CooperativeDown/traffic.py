"""Logical single-owner traffic certificate. No Metal or trial input."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import runpy

HOME=Path(__file__).resolve().parents[1]/'AttentionOwnership'
WIRE='25d6969ab5b3b55724fc5849008cfecc0695883db0c9ee43b31cd03eef3c5067'
M=(2048,2047,2044,2043)
# Last panel of each shape. The address tuples retain the role for disjoint planes.
DIMS={'gate':(5120,17408),'up':(5120,17408),'fused':(5120,17408),'down':(17408,5120)}

def need(x,msg):
    if not x:raise ValueError(msg)

def ownership():
    for name,pin in [('layout.py','ff62d302c0906ca42702564f02bb300ad6a7bd1812ffe93bf0af29f238d8df48'),
                     ('replay.py','db87683f4dd2c793a5807c543b9c66c0726d09036a069d8384629a060eee0f89')]:
        p=HOME/name
        need(p.resolve(strict=True)==p and sha256(p.read_bytes()).hexdigest()==pin,'source')
    raw=runpy.run_path(str(HOME/'replay.py'))['wire']()
    need(len(raw)==299520 and sha256(raw).hexdigest()==WIRE,'map')
    result={}
    for tag,n in ((6,8),(7,16),(8,16)):
        for lane in range(32):
            off=(tag*32+lane)*65*16
            need(unpack_from('<4I',raw,off)==(tag,lane,2,n),'header')
            for i in range(n):
                slot,active,x,y=unpack_from('<4I',raw,off+16*(i+1))
                need(slot==i and active==1,'slot')
                result[tag,lane,i]=(x,y)
    return result

def check_map(coords):
    need(type(coords) is dict and len(coords)==1280,'shape')
    for tag,n in ((6,8),(7,16),(8,16)):
        for lane in range(32):
            for i in range(n):
                x=8*((lane//8)%2)+4*(lane%2)+i%4
                y=4*(lane//16)+(lane//2)%4+8*((i//4)%2)
                if i>=8:
                    if tag==7:y+=16
                    else:x+=16
                xy=coords.get((tag,lane,i))
                need(type(xy) is tuple and xy==(x,y) and all(type(a) is int for a in xy),'coordinate')

def trace(coords,m,role):
    """Each operation is (owner, address, tuple of consuming lanes).
    X and stores use actual plane offsets. RHS consumers are fragment lanes,
    before fanout to four independent row strips. One final K64, no prefetch.
    """
    check_map(coords)
    need(type(m) is int and m in M and role in DIMS,'shape')
    k,n=DIMS[role]
    start=m//64*64 if m%64 else m-64
    result={key:[] for key in ('code','meta','x','store','naive_code','naive_meta')}
    for lane in range(32):
        for step in range(4):
            for half in range(2):
                mat=('gate','up')[half] if role=='fused' else role
                for i in range(0,16,4):
                    x,y=coords[7,lane,i]
                    col=n-32+y if role=='fused' else n-64+32*half+y
                    word=(mat,col*(k//8)+(k-64+16*step+x)//8)
                    meta=(mat,col*(k//64)+k//64-1)
                    result['naive_code'].append((lane,word,(lane,)))
                    result['naive_meta'].append((lane,(step,*meta),(lane,)))
                    # Balance across two neighboring lanes and four related lanes.
                    if lane%2==(i//4)%2:
                        result['code'].append((lane,word,tuple(sorted((lane,lane^1)))))
                    if step==0 and (lane&9)==((i//4)%2+8*(i//8)):
                        result['meta'].append((lane,meta,tuple(sorted(lane^z for z in (0,1,8,9)))))
            for strip in range(4):
                for i in range(8):
                    x,y=coords[6,lane,i]
                    address=min(start+strip*16+y,m-1)*k+k-64+step*16+x
                    result['x'].append((lane,address,(lane,)))
        for strip in range(4):
            for half in range(1 if role=='fused' else 2):
                for i in range(16):
                    x,y=coords[8,lane,i]
                    row=start+strip*16+y
                    if row<m:
                        address=row*n+n-(32 if role=='fused' else 64)+half*32+x
                        result['store'].append((lane,address,(lane,)))
    return result

def verify(coords,m,role,events):
    """Independent inverse from physical indices. Reject any extra fetch."""
    check_map(coords)
    need(type(m) is int and m in M and role in DIMS,'shape')
    k,n=DIMS[role];start=1984;live=m-start
    width=32 if role=='fused' else 64
    expected=defaultdict(list)
    def owner(x,y):return (y%4)*2+(y//4%2)*16+(x//4%2)+(x//8%2)*8
    for mat in (('gate','up') if role=='fused' else (role,)):
        for col in range(n-width,n):
            meta=mat,col*(k//64)+k//64-1
            readers=tuple(sorted(owner(x,col) for x in (0,4,8,12)))
            expected['meta'].append((readers[col//8%4],meta,readers))
            for step in range(4):
                for lane in readers:
                    expected['naive_meta'].append((lane,(step,*meta),(lane,)))
                for h in range(2):
                    addr=mat,col*(k//8)+k//8-8+2*step+h
                    pair=readers[2*h:2*h+2]
                    expected['code'].append((pair[col//8%2],addr,pair))
                    for lane in pair:expected['naive_code'].append((lane,addr,(lane,)))
    for row in range(start,start+64):
        for x in range(k-64,k):
            lane=owner(x,row)
            expected['x'].append((lane,min(m-1,row)*k+x,(lane,)))
        if row<m:
            for col in range(n-width,n):
                lane=owner(col,row)
                expected['store'].append((lane,row*n+col,(lane,)))
    need(type(events) is dict and set(events)==set(expected),'streams')
    for key,items in expected.items():
        actual=events[key]
        need(type(actual) is list and len(actual)==len(items),'count '+key)
        for record in actual:
            need(type(record) is tuple and len(record)==3,'record')
            lane,a,readers=record
            need(type(lane) is int and type(readers) is tuple and all(type(x) is int for x in readers),'lanes')
            if key in ('store','x'):need(type(a) is int,'offset')
            else:
                need(type(a) is tuple and len(a)==(3 if key=='naive_meta' else 2)
                     and type(a[-1]) is int and type(a[-2]) is str and
                     (len(a)==2 or type(a[0]) is int),'address')
        need(Counter(items)==Counter(actual),'ownership '+key)
    def multiplicities(key):
        counts=Counter(a[-2:] if key=='naive_meta' else a for _,a,_ in events[key])
        return dict(sorted(Counter(counts.values()).items()))
    return dict(reads_and_stores={key:len(events[key]) for key in sorted(events)},
                multiplicity={key:multiplicities(key) for key in sorted(events)},
                live_rows=live,discarded_rows=64-live,clamped_x=(64-live)*64,
                k16_per_output=k//16,eligible=False,emitted_traffic_known=False)
