"""Synthetic CPU dataflow oracle. No attempt to reproduce Metal fast math."""
from math import inf,isfinite
from pathlib import Path
import runpy
import struct


api=runpy.run_path(str(Path(__file__).with_name("work.py")))
slot,limits,require=(api[k] for k in ("slot","limits","require"))
F=struct.Struct("<f")
U=struct.Struct("<I")


def fp(x):
    return F.unpack(F.pack(x))[0]


def raw(value):
    require(isfinite(value),"nonfinite")
    return U.unpack(F.pack(value))[0]


def value(bits):
    x=F.unpack(U.pack(bits))[0]
    require(isfinite(x),"nonfinite wire")
    return x


def bf(x):
    # Nearest even for this finite reference.
    w=raw(x)
    result=(w+0x7fff+((w>>16)&1))>>16
    require(result&0x7f80!=0x7f80,"BF16 overflow")
    return result


def fixture(j,past):
    # Synthetic dot. Exactly one selected BF16 coordinate per K16, Q=1.
    # K terms are multiples of 1/32, so every FP32 prefix is exact.
    # Current BF16 differs from the 4-bit grid. No history after past.
    live=j>=past
    k=[(((13*j+5*t+(j>>t))&15)-7)/8+(1/32 if live else 0) for t in range(8)]
    values=tuple((((j*11+j//13+7*d)&15)-8)/8+(1/32 if live else 0) for d in range(3))
    return tuple(k),values


def baseline(past,row,stop):
    """Independent ordered scalar recurrence. No row beyond row is accessible."""
    hi,total,acc=-inf,0.0,[0.,0.,0.]
    for start in range(0,stop*32,32):
        data=[fixture(j,past) for j in range(start,min(start+32,row+1))]
        scores=[sum(k) for k,_ in data]
        mx=max(scores+[hi])
        scale=fp(2.0**(hi-mx))
        total=fp(total*scale)
        acc=[fp(z*scale) for z in acc]
        for s,(_,v) in zip(scores,data,strict=True):
            p=fp(2.0**(s-mx))
            total=fp(total+p)
            for d in range(3):
                acc[d]=fp(acc[d]+p*v[d])
        hi=mx
        yield tuple(map(raw,[hi,total,*acc]))


def split(past,m,row,*,bank_count=2,reverse=False,delta=0,live_offset=0,packet_flip=0):
    """One live row carried on four illustrative lanes.

    Test an independent mask, wire and two alternating slab buffers. The actual
    shader transfers each physical lane without interpreting its row layout.
    """
    require(past<=row<past+m and bank_count in (1,2),"row")
    fast,stop=limits(past,m,(row-past)//64)
    shared=[None]*2304
    hi,total,acc=-inf,0.0,[0.,0.,0.]
    owner=[None,None]
    for tick in range(stop+1):
        # No dependence on whether the producer or the consumer issues first.
        for sender in ((False,True) if reverse else (True,False)):
            t=tick if sender else tick-1
            if not 0<=t<stop:
                continue
            bank=t%bank_count
            if sender:
                require(owner[bank] is None,"read/write collision")
                owner[bank]=t
                s=[]
                for j in range(32*t,32*t+32):
                    if t>=fast and (j>row+delta or j>=past+m):
                        s.append(-inf)
                        continue
                    q=0.
                    for k in fixture(j,past+live_offset)[0]:
                        q=fp(q+k)
                    s.append(q)
                mx=max(hi,max(s))
                f=raw(2.0**(hi-mx))
                hi=mx
                for j,z in enumerate(s):
                    shared[slot(bank,0,j//8,j%8)]=raw(2.0**(z-hi))
                for lane in range(4):
                    shared[slot(bank,0,lane,16)]=f
            else:
                require(owner[bank]==t,"unpublished packet")
                owner[bank]=None
                # hi may now belong to the next slab. It is not used by PV.
                f=value(shared[slot(bank,2,0,16)])
                total=fp(total*f)
                acc=[fp(a*f) for a in acc]
                for offset in (0,16):
                    for j in range(offset,offset+16):
                        p=value(shared[slot(bank,2,j//8,j%8)]^packet_flip)
                        total=fp(total+p)
                        index=32*t+j
                        v=fixture(index,past+live_offset)[1] if index<past+m else (0.,)*3
                        acc=[fp(a+p*b) for a,b in zip(acc,v,strict=True)]
                yield tuple(map(raw,[total,*acc]))
    require(owner==[None,None],"drain")


def compare(past,m,row,**options):
    _,stop=limits(past,m,(row-past)//64)
    count=0
    final=None
    for a,b in zip(baseline(past,row,stop),split(past,m,row,**options),strict=True):
        require(a[1:]==b,"FP32 recurrence")
        count+=1
        final=b
    require(count==stop and value(final[0])>0,"length")
    inv=fp(1/value(final[0]))
    return dict(slabs=count,endpoint=[bf(value(w)*inv) for w in final[1:]])


def wire(count,reverse=False):
    """Exercise all 2,304 words using signed zeros, subnormals and non-BF16 values."""
    boxes=[None]*2304
    sent=read=0
    for tick in range(count+1):
        for producer in ((False,True) if reverse else (True,False)):
            i=tick if producer else tick-1
            if not 0<=i<count:
                continue
            for sg in range(2):
                for lane in range(32):
                    for w in range(18):
                        word=(0,0x80000000,1,0x3f808001,0xc0ffeefe)[(i+sg+lane+w)%5]
                        packet=(i,sg,lane,w,word)
                        at=slot(i&1,sg if producer else sg+2,lane,w)
                        if producer:
                            require(boxes[at] is None,"busy")
                            boxes[at]=packet
                            sent+=1
                        else:
                            require(boxes[at]==packet and raw(value(word))==word,"changed bits")
                            boxes[at]=None
                            read+=1
    require(not any(boxes) and sent==read==count*1152,"length")
    return sent
