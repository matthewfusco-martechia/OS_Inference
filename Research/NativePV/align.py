"""Offline single-tail renderer. No build or execution."""
from pathlib import Path
from hashlib import sha256
from struct import unpack_from,pack_into
import runpy

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent/'AttentionFragments'
META='25d6969ab5b3b55724fc5849008cfecc0695883db0c9ee43b31cd03eef3c5067'
HOST='f0f75db26212d9566b5fb76a4e733b38a0a054f6c4700445f19b28d09cdd9712'
STRICT='f3d174f392d4485c48ff0b1df3deb557b001839d6298d8cfa85a34a47a5bfc5c'
TAIL='4cb0a6332d88935564f734ee06579b92d200dda24e21fc817cb7898179eef5e0'
INPUT='beaa80163302482afecb4587b429e562bf2650978afb54bdb3f94a938ca94ec8'
IDEAL='cc3a4926458510613a3441485730a54861b9a731a9ff276b85ac51798231896b'
METAL="49a9ab3f35d97eaeed83c92f39a1e7baa1e6dcedf1765f5a63d034f4cd1ee54e"
SIZE=1179648
ANCHOR=b'    Stile.load(prob + (j*64 + tm)*32, 32);'
def need(ok,label):
    if not ok: raise ValueError(label)
def sha(b): return sha256(b).hexdigest()
def pinned(path,pin):
    need(path.resolve(strict=True)==path,'path')
    b=path.read_bytes()
    need(sha(b)==pin,path.name)
    return b

def xy(tag,lane,i):
    # Swift BaseNAXFrag.get_coord gives legacy column start and row start.
    q=lane>>2
    x=4*((q&2)|(lane&1))
    y=(q&4)|((lane>>1)&3)
    if tag in (3,4,5):
        mask=1 if tag==3 else 3
        return x//2+(i&1)+8*((i>>1)&mask),y+8*(i>>(2 if tag==3 else 3))
    return x+i%4+16*(i>=8 and tag!=7),y+8*((i>>2)&1)+16*(i>=8 and tag==7)

def validate(blob):
    need(type(blob) is bytes and len(blob)==299520,'metadata length')
    for tag in range(9):
        seen=set()
        w,h=(16,16) if tag%3==0 else (16,32) if tag==7 else (32,16)
        n=w*h//32
        for l in range(32):
            start=1040*(32*tag+l)
            need(unpack_from('<4I',blob,start)==(tag,l,2,n),'rank/shape')
            for i in range(64):
                rec=unpack_from('<4I',blob,start+(i+1)*16)
                if i>=n:
                    need(rec==(i,2,0xffffffff,0xffffffff),'padding')
                    continue
                x,y=xy(tag,l,i)
                need(rec==(i,1,x,y) and x<w and y<h and (x,y) not in seen,'ownership')
                seen.add((x,y))
        need(len(seen)==w*h,'holes')
    need(sha(blob)==META,'registered metadata')

def original():
    path=PUBLIC/'precision.py'
    pinned(path,'a80ef7fb9885872f5202fe74c8bfa3949daf203a1b1b93d07c2be2b86e815503')
    p=runpy.run_path(str(path))
    a=p['control']()
    host,shader=a['material']()
    strict=p['strict'](shader)
    need(sha(host)==HOST and sha(strict)==STRICT and strict.count(ANCHOR)==1,'prior material')
    return a,host,strict

def wire():
    """Reconstruct the measured nine-plane coordinate wire. Never read private captures."""
    p=HERE.parent/'AttentionOwnership/replay.py'
    pinned(p,'db87683f4dd2c793a5807c543b9c66c0726d09036a069d8384629a060eee0f89')
    return runpy.run_path(str(p))['wire']()

def material():
    validate(wire())
    _,host,strict=original()
    body=strict[:strict.index(ANCHOR)]+pinned(HERE/'pv.metal.in',TAIL)
    need(body.count(b'threadgroup_barrier(')==strict.count(b'threadgroup_barrier('),'barrier')
    need(sha(body)==METAL,"shader drift")
    return host,body

def fixture():
    data,gold=original()[0]['fixture']()
    need(sha(data)==INPUT and sha(gold)==IDEAL and len(gold)==SIZE,'fixture')
    return data,gold

def route(l,i):
    """Future softmax transfer hypothesis only. No change of logical K."""
    source=(l&22)|((l>>3)&1)|((i&2)<<2)
    slot=(i&5)|((l&1)<<1)
    return source,slot

def replay():
    """Address and arithmetic proof for pinned dyadics only. QK remains untouched."""
    validate(wire())
    data,gold=fixture()
    result=bytearray(b'\xff'*SIZE)
    for j,h in enumerate((0,4,5,39)):
        # Do not score QK here. Keep the original expected QK bytes.
        base=j*131072
        result[base:base+65536]=gold[base:base+65536]
        for tm in (0,16,32,48):
            p=[[None]*256 for _ in range(2)]
            for lane in range(32):
                for i in range(8):
                    x,y=xy(3,lane,i)
                    idx=(j*64+tm+y)*32+x
                    for ik in range(2):
                        a=unpack_from('<f',data,786432+4*(idx+16*ik))[0]
                        need(0<=a<=1 and a*8192==int(a*8192),'P')
                        p[ik][16*y+x]=int(a*8192)
            for strip in range(0,8,2):
                acc=[0]*512
                for ik in range(2):
                    b=[None]*512
                    for lane in range(32):
                        for i in range(16):
                            x,y=xy(4,lane,i)
                            v=(ik*16+y)*1024+(h//5)*128+strip*16+x
                            word=unpack_from('<H',data,720896+2*v)[0]
                            val=unpack_from('<f',(word<<16).to_bytes(4,'little'))[0]
                            need(abs(val*32)<=31 and val*32==int(val*32),'V')
                            b[32*y+x]=int(val*32)
                    for slot in range(512):
                        x,y=xy(5,slot//16,slot%16)
                        acc[slot]+=sum(p[ik][y*16+k]*b[k*32+x] for k in range(16))
                        idx=j*32768+16384+ik*8192+(tm+y)*128+strip*16+x
                        need(unpack_from('<I',result,4*idx)[0]==0xffffffff,'FP32 overlap')
                        pack_into('<f',result,4*idx,acc[slot]/262144)
                        if ik==1:
                            word=unpack_from('<I',result,4*idx)[0]
                            offset=524288+2*((tm+y)*5120+h*128+strip*16+x)
                            need(unpack_from('<H',result,offset)[0]==0xffff,'BF16 overlap')
                            pack_into('<H',result,offset,(word+32767+((word>>16)&1))>>16)
    need(result==gold,'PV or poison')
    return dict(p_staged=8192,v_read=65536,pv=65536,bf16=32768,poison=294912,qk_rescored=False)
