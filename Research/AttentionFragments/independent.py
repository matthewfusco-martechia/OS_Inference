"""Second byte-level arithmetic check. No execution, file or device interfaces."""
from hashlib import sha256
from functools import lru_cache
from struct import pack,unpack,iter_unpack

INPUT='beaa80163302482afecb4587b429e562bf2650978afb54bdb3f94a938ca94ec8'
EXPECTED='cc3a4926458510613a3441485730a54861b9a731a9ff276b85ac51798231896b'
HOST='69e2b90f6aead96e7b6b14cc97bb946c1e49dc3e6a5bac0dd049a5abecf4cdec'
SHADER='a0261751ab649333037c3d1f243b45f1d8cbd66a8c01031826c0ec5feab33c3a'
HEADS=(0,4,5,39)
SIZE=1179648
def need(condition,why):
    if not condition: raise ValueError(why)
def sha(b): return sha256(b).hexdigest()

def reconstruct_host(roles,header,template,tail):
    # Reconstruct directly from the public role and reference templates.
    need(header.startswith(b'#pragma once\n'),'header')
    bindings=roles.split(b'static int run(',1)[0].replace(b'#include "fixture.hpp"',header.split(b'\n',1)[1])
    prefix=template.split(b'static int capture(',1)[0].replace(b'// @ROLE_BINDINGS',bindings)
    host=prefix+tail.replace(b'@PIN@',','.join(map(str,bytes.fromhex(INPUT))).encode())
    need(sha(host)==HOST,'host drift')
    return host

def inspect(host,metal):
    need(sha(host)==HOST and sha(metal)==SHADER,'observer source')
    base,probe=metal.split(b'\n// Synthetic fragment observation only.')
    need(sha(base)=='eb5e9bb8c5188de6ed7c5349543572963e07c9ab97d37ffffdc2571a2be661f3','attention source')
    need(b'dispatch(queue,pipe,4,1,128,{{q},{k},{v},{p},{words},{bfout}})' in host,'ABI')
    for i,key in enumerate((b'q',b'denseK',b'denseV',b'prob',b'words',b'resultRows')):
        need(key+b' [[buffer('+str(i).encode()+b')]]' in probe,'slot')
    need(b'transpose_b,\n        true,\n        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate' in base,'precision')
    return dict(original_host=True,descriptor_relaxed=True,guarded_bytes=819200+SIZE+6*512)

def ownership():
    """Enumerate device store addresses using the helper's lane map, including both fragments."""
    fp=bytearray(131072)
    bf=bytearray(327680)
    for j,h in enumerate(HEADS):
        for sg in range(4):
            for lane in range(32):
                x=4*(((lane>>2)&2)|(lane&1))
                y=16*sg+((lane>>2)&4)+((lane>>1)&3)
                for row in (y,y+8):
                    for col in range(x,x+4):
                        for t in range(8):
                            fp[j*32768+t*2048+row*32+col]+=1
                            fp[j*32768+t*2048+row*32+col+16]+=1
                        for f in range(8):
                            pos=row*128+f*16+col
                            for k in range(2):
                                fp[j*32768+16384+k*8192+pos]+=1
                            bf[row*5120+h*128+f*16+col]+=1
    need(fp.count(1)==len(fp) and bf.count(1)==32768 and bf.count(0)==294912,'overlap')
    return dict(fp_writes=len(fp),bf_writes=bf.count(1),poison=bf.count(0))

def _mix(n):
    for shift,c in ((16,0x7feb352d),(15,0x846ca68b)):
        n=((n^(n>>shift))*c)&0xffffffff
    return n^(n>>16)

def stimulus():
    block=bytearray()
    for heads,rows,chosen,seed,mod,den in (
        (40,64,HEADS,11111,127,64),(8,32,(0,1,7),22222,127,64),(8,32,(0,1,7),33333,63,32)):
        for row in range(rows):
            for head in range(heads):
                if head not in chosen:
                    block.extend(b'\xff'*256)
                else:
                    for c in range(128):
                        n=_mix(seed+(row*heads+head)*128+c)%mod-mod//2
                        b=pack('<f',n/den)
                        need(b[:2]==bytes(2),'not BF16')
                        block.extend(b[2:])
    for h in HEADS:
        for i in range(2048):
            row,col=divmod(i,32)
            v=1.0 if row%32==col else 0.0 if col>row else (_mix(44444+h*2048+i)%8191+1)/8192
            block.extend(pack('<f',v))
    need(len(block)==819200 and sha(block)==INPUT,'fixture')
    return bytes(block)

def _reduce(p,bits):
    if not p or bits==24: return p
    n=round(p*8192)
    quantum=1<<max(0,n.bit_length()-bits)
    return round(n/quantum)*quantum/8192

def cast(x):
    return round(unpack('<I',pack('<f',x))[0]/65536)

@lru_cache(maxsize=3)
def expected(bits=24):
    """Binary64 dot products on unpacked BF16/float dyadics. 8 and 11 are diagnostic only."""
    need(bits in (24,11,8),'precision')
    wire=stimulus()
    def matrix(offset,r,h):
        start=offset+256*(r+h)
        return unpack('<128f',b''.join(b'\0\0'+v for v, in iter_unpack('<2s',wire[start:start+256])))
    buf=bytearray()
    final=bytearray(b'\xff'*655360)
    for group,h in enumerate(HEADS):
        q=[matrix(0,i*40,h) for i in range(64)]
        k=[matrix(655360,i*8,h//5) for i in range(32)]
        v=[matrix(720896,i*8,h//5) for i in range(32)]
        vals=unpack('<2048f',wire[786432+8192*group:786432+8192*(group+1)])
        p=[tuple(_reduce(x,bits) for x in vals[i:i+32]) for i in range(0,2048,32)]
        for left,right in ((q,k),(p,list(zip(*v)))):
            width=len(right)
            carry=[0.0]*(width*64)
            for base in range(0,len(left[0]),16):
                chunks=[y[base:base+16] for y in right]
                for i,a in enumerate(left):
                    x=a[base:base+16]
                    for j,y in enumerate(chunks):
                        carry[i*width+j]+=sum(map(float.__mul__,x,y))
                buf.extend(pack('<%df'%len(carry),*carry))
        for i in range(64):
            start=256*(40*i+h)
            final[start:start+256]=pack('<128H',*map(cast,carry[128*i:128*i+128]))
    result=bytes(buf+final)
    need(len(result)==SIZE and (bits!=24 or sha(result)==EXPECTED),'independent reference')
    return result

def compare(raw,gold):
    counts={'qk':0,'pv':0,'bf16':0,'poison':0}
    first={}
    for start,end,fmt in [(0,524288,'<I'),(524288,SIZE,'<H')]:
        for i,((x,),(y,)) in enumerate(zip(iter_unpack(fmt,raw[start:end]),iter_unpack(fmt,gold[start:end]),strict=True)):
            if x==y: continue
            if start:
                row,t=divmod(i,5120)
                h,col=divmod(t,128)
                key='bf16' if h in HEADS else 'poison'
                step=None
            else:
                j,t=divmod(i,32768)
                h=HEADS[j]
                if t<16384: key='qk';step,t=divmod(t,2048);row,col=divmod(t,32)
                else: key='pv';step,t=divmod(t-16384,8192);row,col=divmod(t,128)
            if key not in first:
                first[key]=dict(head=h,row=row,column=col,panel=step,expected=y,observed=x)
            counts[key]+=1
    return dict(counts=counts,first=first)

def score(raw,*,diagnose=False):
    need(type(raw) is bytes and len(raw)==SIZE,'bare stream length')
    r=compare(raw,expected())
    good=not any(r['counts'].values())
    result=dict(**r,exact=good,sha256=sha(raw),service_eligible=False)
    if diagnose and not good:
        result['distance_to_narrowed_P']={str(b):compare(raw,expected(b))['counts'] for b in (8,11)}
    return result

def require_exact(raw):
    report=score(raw)
    need(report['exact'] is True,'mismatch')
    return report
