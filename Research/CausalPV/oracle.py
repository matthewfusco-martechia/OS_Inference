"""Offline synthetic inputs and independent reference only. Never writes to disk."""
from hashlib import sha256
from struct import pack,unpack
from fractions import Fraction as F

M=2048
Q_BYTES=M*40*128*2
INPUT=2*Q_BYTES+3*M*8*128*2*2


def require(v,label):
    if not v:
        raise ValueError(label)


def sha(raw):
    return sha256(raw).hexdigest()


def f(x):
    return unpack('<f',pack('<f',x))[0]


def bf(x):
    u=unpack('<I',pack('<f',x))[0]
    require((u>>23)&255!=255,'nonfinite')
    return (u+32767+((u>>16)&1))>>16


def tile(values):
    b=bytearray(256)
    for c,x in values.items():
        b[2*c:2*c+2]=pack('<H',bf(x))
    return bytes(b)


def blocks():
    """Generated token-major LE BF16. Alternate history uses native affine4."""
    for chunk in range(2):
        amp=4 if chunk==0 else 1
        q={3:15.6875*amp,4:-.0033721923828125*amp,5:2**-19*amp}
        yield tile(q)*(40*M)
        for is_v in (False,True):
            common={0:-8,1:7,64:-8,65:7}
            def row(r):
                history=r<M*chunk
                if is_v:
                    x={31:.25,32:-.375,2046:2,2047:.25,2048:-.375,2049:4}.get(r,0)
                    if history:
                        x=round(x+8)-8
                    return b''.join(tile({**common,2:x,66:h}) for h in range(8))
                a={32:.25,33:.375,2048:1,2049:2}.get(r,0)
                x={2047:.25,2048:-.375}.get(r,0)
                if history:
                    a,x=round(a+8)-8,round(x+8)-8
                k={**common,2:x,3:a,4:a,5:a}
                if r==2047:
                    k.update({64:-3,65:1,66:-.5390625})
                    if history:
                        # Codes 0,15,9 and then 11. Stored BF16 scale and bias.
                        k.update({i:.2734375*{64:0,65:15,66:9}.get(i,11)-3
                                  for i in range(64,128)})
                return tile(k)*8
            normal=row(0)
            special={r:row(r) for r in (31,32,33,2046,2047,2048,2049)}
            yield b''.join(special.get(i,normal) for i in range((chunk+1)*M))


def fixture():
    data=b''.join(blocks())
    require(len(data)==INPUT and sha(data)==INPUT_SHA,'input drift')
    return data


INPUT_SHA='6d38131a084a8a45fdecb9e6da13655e84482d0cded76353f8f77d523f8a85ed'
GOLD_SHA='1e460aad95a8b96acfd4d839233c408f3b37174b5c095857714eb7e5a9a99f6c'
TRACE=2*2*4*64*3*768*4
OUTPUT=4*Q_BYTES+TRACE
FLOOR=-float.fromhex('0x1.fffffep127')
SCALE=f(f(128**-.5)*f(1.44269504089))
POISON=b'\xff'*3072
HEADS=(0,4,5,39)


def mass(chunk,n):
    """Direct prefix [0,n) in unnormalized real weights. V2 in eighths."""
    if chunk:
        return (n+3*(n>2048)+15*(n>2049),
                16*(n>2046)-12*(n>2048)+512*(n>2049),
                4 if n>2049 else 2 if n>2048 else 0)
    return (n+3*(n>32)+7*(n>33),
            2*(n>31)-12*(n>32)+16*(n>2046)+2*(n>2047),
            3 if n>33 else 2 if n>32 else 0)


def vector(kvh,chunk,n,peak):
    if not n:
        return [0.0]*128
    den,num,_=mass(chunk,n)
    u=den/(1<<peak)
    v=[0.0]*128
    v[0]=v[64]=-8*u
    v[1]=v[65]=7*u
    v[2]=num/(8<<peak)
    v[66]=kvh*u
    return v


def context(row):
    """Ideal BF16 via integer-ratio nearest-even, checked against FP32 normalization."""
    den,num,peak=mass(row//M,row+1)
    if num:
        a=abs(num)
        b=8*den
        e=a.bit_length()-b.bit_length()
        if (a<<max(-e,0)) < (b<<max(e,0)):
            e-=1
        bits=((num<0)<<15)+((126+e)<<7)+round(F(a,b)*F(2)**(7-e))
    else:
        bits=0
    normalize=f(num/(8<<peak)*f((1<<peak)/den))
    require(bf(normalize)==bits,'BF16 double rounding at '+str(row))
    core=bytearray(tile({0:-8,1:7,64:-8,65:7}))
    core[4:6]=pack('<H',bits)
    groups=[]
    for h in range(8):
        core[132:134]=pack('<H',bf(h))
        groups.append(bytes(core)*5)
    return b''.join(groups)


def record(chunk,tile_id,h,q,slot):
    base=chunk*M+tile_id*64+(slot-1)*32
    if base<0:
        return POISON
    end=q+1
    n0=min(base,end)
    n1=min(base+16,end)
    n2=min(base+32,end)
    d0,_,m0=mass(chunk,n0)
    d2,_,m2=mass(chunk,n2)
    logits={2048:2,2049:4} if chunk else {32:2,33:3}
    raw=[logits.get(base+i,0) for i in range(32)]
    mask=[v if base+i<end else FLOOR for i,v in enumerate(raw)]
    prob=[2.0**(v-m2) if base+i<end else 0.0 for i,v in enumerate(raw)]
    meta=pack('<8I',0x61363257,chunk,q,h,base,int(slot>0),slot,h//5)
    header=pack('<6f',m0 if n0 else FLOOR,m2,2.0**(m0-m2) if n0 else 0.0,
                d0/(1<<m0),d0/(1<<m2),d2/(1<<m2))
    rcp=f((1<<m2)/d2)
    header+=(pack('<f',rcp) if slot==2 else POISON[:4])+pack('<f',SCALE)
    vec=[vector(h//5,chunk,n,p) for n,p in ((n0,m0),(n0,m2),(n1,m2),(n2,m2))]
    final=pack('<128f',*(x*rcp for x in vec[3])) if slot==2 else POISON[:512]
    return (meta+header+pack('<96f',*raw,*mask,*prob)+
            b''.join(pack('<128f',*x) for x in vec)+final+POISON[:64])


def records():
    for ch in range(2):
        for t in (0,31):
            for h in HEADS:
                for row in range(ch*M+t*64,ch*M+t*64+64):
                    for slot in range(3):
                        yield (ch,t,h,row,slot),record(ch,t,h,row,slot)


def reference():
    for _ in range(2):
        for row in range(4096):
            yield context(row)
    for _,raw in records():
        yield raw


def compare(actual,want,width,where):
    if actual!=want:
        for i in range(0,len(want),width):
            if actual[i:i+width]!=want[i:i+width]:
                raise ValueError((where,'word',i//width,actual[i:i+width].hex(),want[i:i+width].hex()))
        raise ValueError('length')


def score(inputs,output):
    require(type(inputs) is bytes and len(inputs)==INPUT and sha(inputs)==INPUT_SHA,'input')
    require(type(output) is bytes and len(output)==OUTPUT,'payload')
    view=memoryview(output)
    for row in range(4096):
        expected=context(row)
        for phase in (0,1):
            start=(phase*4096+row)*10240
            compare(view[start:start+10240],expected,2,('context',phase,row))
    start=4*Q_BYTES
    for key,expected in records():
        compare(view[start:start+3072],expected,4,('trace',*key))
        start+=3072
    require(start==OUTPUT,'coverage')
    digest=sha(output)
    require(digest==GOLD_SHA,'reference drift')
    return dict(context_words=4*Q_BYTES//2,trace_words=TRACE//4,
                output_sha256=digest,credit=False,launch_allowed=False)
