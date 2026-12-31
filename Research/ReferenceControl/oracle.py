"""Integer-only reconstruction of the synthetic query rows. No generated host execution."""
from hashlib import sha256
import math,struct

K=5120
PACKED='a601ba8d687c187779b9f603b0caaacd67e1a2cce864ad8093e2bdf4fe673089'
def need(ok,msg):
    if not ok:raise ValueError(msg)
def digest(buf):return sha256(buf).hexdigest()

def mix(v):
    v=((v^(v>>16))*0x7feb352d)&0xffffffff
    v=((v^(v>>15))*0x846ca68b)&0xffffffff
    return v^(v>>16)

def bf_units(n):
    # Scale 2^-16. Round the integer magnitude to eight binary digits, ties to even.
    unit=1<<max(0,abs(n).bit_length()-8)
    q,r=divmod(abs(n),unit)
    return (-1 if n<0 else 1)*unit*(q+(2*r>unit or (2*r==unit and q%2==1)))

def bits(n,scale,fraction):
    if n==0:return 0
    exponent=abs(n).bit_length()-1
    mantissa,rem=divmod(abs(n)<<fraction,1<<exponent)
    need(not rem and 0<127+exponent-scale<255,'not exactly representable')
    return ((n<0)<<(fraction+8))|((127+exponent-scale)<<fraction)|(mantissa-(1<<fraction))

def operands():
    x=[mix(i+1234567)%255-127 for i in range(16*K)]
    w=[]
    for group in range(32*K//64):
        h=mix(group+98627)
        scale,bias=129+(h&63),-8*(128+((h>>6)&63))
        for i in range(group*8,group*8+8):
            codes=mix(i+12711111)
            for _ in range(8):
                w.append(bf_units(scale*(codes%16)+bias))
                codes>>=4
    return x,w

def wire(x,w):
    def data(v,s):
        return struct.pack('<%dH'%len(v),*(bits(n,s,7) for n in v))
    a,b=data(x,7),data(w,16)
    packed=b''.join(buf[i:i+32] for buf in (a,b) for i in range(0,len(buf),2*K))
    need(len(packed)==1536 and digest(packed)==PACKED,'first panel')
    return a,b

def accumulate(carry,terms):
    # Every subtotal is a multiple of this unit. Count incoming carry exactly once.
    bound=abs(carry)+sum(map(abs,terms))
    unit=1
    if bound>1<<24:
        gcd=math.gcd(carry,*terms)
        unit=gcd & -gcd
    need(bound<=unit*(1<<24),'insufficient FP32 granularity')
    return carry+sum(terms),bound,unit

def exact_planes(x,w):
    need(len(x)==16*K and len(w)==32*K,'row count')
    words=[None]*(512*K//16)
    largest=0
    coarse=[]
    for r in range(16):
        for c in range(32):
            carry=0
            for j in range(0,K,16):
                aa=r*K+j
                bb=c*K+j
                terms=[x[aa+i]*w[bb+i] for i in range(16)]
                carry,bound,unit=accumulate(carry,terms)
                largest=max(largest,bound)
                if unit>1:coarse.append((r,c,j,unit))
                need(carry!=0,'ambiguous signed zero')
                words[j//16*512+r*32+c]=bits(carry,23,23)
    return struct.pack('<%dI'%len(words),*words),largest,coarse
