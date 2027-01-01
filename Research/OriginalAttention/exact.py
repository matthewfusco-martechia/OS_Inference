"""Small, file-free, post-review diagnostic. All input/output words little-endian."""
import struct
from fractions import Fraction as F
from hashlib import sha256
SITES=((15,21),(16,32),(22,9),(2048,4))
INPUT='8591440d593bafbecab004179006a3e1eb574ab5726704cdddf27eb6472fe111'
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return sha256(b).hexdigest()

# Every finite binary32 word is an integer times 2^-149.
UNIT=1<<149
def units(n):
    need(type(n) is int and 0<=n<1<<32,'word')
    e=n>>23&255
    need(e<255,'nonfinite')
    m=(n&0x7fffff)+(0x800000 if e else 0)
    return (-m if n>>31 else m)<<max(0,e-1)
def integer(a,b):
    q,r=divmod(a,b)
    return q+int(2*r>b or (2*r==b and q%2))
def rn(n,d=1,width=23):
    """(n/d) units, encoded directly as binary32 or BF16."""
    need(d>0,'divisor')
    x=abs(n)
    k=max(0,x.bit_length()-d.bit_length())
    if x<(d<<k):k-=1
    shift=max(23,k)-width
    mag=((shift+width-23)<<width)+integer(x,d<<shift)
    need(mag<255<<width,'overflow')
    return mag|((n<0)<<(width+8))
def mul(a,b):
    x,y=units(a),units(b)
    return rn(x*y,UNIT) if x*y else ((a^b)&0x80000000)
def add(a,b):
    return 0x80000000 if a==b==0x80000000 else rn(units(a)+units(b))
def bf(n):
    return rn(units(n),width=7) if n!=0x80000000 else 0x8000
def reduce16(xs):
    need(len(xs)==16,'K16')
    while len(xs)>1:xs=[add(a,b) for a,b in zip(xs[::2],xs[1::2])]
    return xs[0]

def panel(p,v,seed,actual):
    """Conditional on the captured input accumulator for this single panel."""
    need(len(p)==len(v)==16,'shape')
    need(all(0<=z<=0x3f800000 for z in p),'P')
    full=[units(z) for z in p]
    cut=[units(z&0xffffe000) for z in p]
    half=[a if z>=0x38800000 else (a>>125)<<125 for a,z in zip(cut,p)]
    vals=[units(z<<16) for z in v]
    carry=units(seed)*UNIT
    terms=[a*b for a,b in zip(cut,vals)]
    total=carry+sum(terms)
    magnitude=abs(carry)+sum(map(abs,terms))
    once=rn(total,UNIT)
    pred={'chop_once':once,'full_once':rn(carry+sum(a*b for a,b in zip(full,vals)),UNIT)}
    if cut!=half:pred['half_rtz_once']=rn(carry+sum(a*b for a,b in zip(half,vals)),UNIT)
    if any(t!=0 for t in terms):
        leaves=[rn(t,UNIT) for t in terms]
        pred['chop_pairwise']=add(seed,reduce16(leaves))
        seq=seed
        for t in leaves:seq=add(seq,t)
        pred['chop_serial']=seq
    return dict(seed=seed,actual=actual,predictions=pred,matching=[k for k,z in pred.items() if z==actual],
                exact_minus_observed=str(F(total-units(actual)*UNIT,UNIT*UNIT)),
                cancellation=None if total==0 else str(F(magnitude,abs(total))),
                below_half_normal=sum(0<z<0x38800000 for z in p),half_changes=sum(x!=y for x,y in zip(cut,half)))

def normalize(carry,den,reciprocal,normalized,context):
    x,y=units(carry),units(den)
    need(y>0 and units(reciprocal)>0,'denominator')
    expected=rn(UNIT*UNIT,y)
    product=mul(carry,reciprocal)
    need(product==normalized and bf(product)==context,'normalized store')
    ratio=rn(x*UNIT,y)
    return dict(carry=carry,denominator=den,reciprocal=reciprocal,reciprocal_rne=expected,
                normalized=normalized,bf16=context,midpoint_distance=(normalized&65535)-32768,
                rne_reciprocal_product=bf(mul(carry,expected)),division_fp32=bf(ratio),
                direct_ratio_bf16=rn(x*UNIT,y,7))

def point(row,h,d,fetch,vword,context):
    c=row//2048
    need((row,h) in SITES and type(d) is int and 0<=d<128,'site')
    prior=None
    report=[]
    for slot in range(0 if c else 1,3):
        u=fetch(slot)
        start=c*2048+(slot-1)*32
        need(len(u)==768 and tuple(u[:8])==(0x61363257,c,row,h,start,int(slot>0),slot,h//5),'trace coordinate')
        if prior is not None:
            need((u[8],u[11],u[112+d])==(prior[9],prior[13],prior[496+d]),'carry link')
        elif not c:need(u[112+d]==u[11]==0,'initial')
        need(mul(u[112+d],u[10])==u[240+d] and mul(u[11],u[10])==u[12],'scaled state')
        p=u[80:112]
        need(all(n==0 for j,n in enumerate(p) if start+j>row),'masked P')
        den=add(add(u[12],reduce16(p[:16])),reduce16(p[16:]))
        need(den==u[13],'sum')
        halves=[]
        for j in (0,16):
            v=[vword(start+j+i,h//5,d) for i in range(16)]
            halves.append(panel(p[j:j+16],v,u[240+d if not j else 368+d],u[368+d if not j else 496+d]))
        report.append(dict(start=start,denominator=den,panels=halves))
        prior=u
    return dict(row=row,head=h,channel=d,prior_unsampled_keys=2016 if c else 0,slabs=report,
                normalization=normalize(u[496+d],u[13],u[14],u[624+d],context))

def inspect(wire,stimulus,*,wire_sha):
    need(type(wire) is bytes and len(wire)==93323264 and sha(wire)==wire_sha,'wire')
    need(type(stimulus) is bytes and len(stimulus)==67108864 and sha(stimulus)==INPUT,'stimulus')
    channels=(29,77,126,13)
    out=[]
    for rank,((r,h),d) in enumerate(zip(SITES,channels)):
        need(type(d) is int and 0<=d<128,'channel')
        c,local=divmod(r,2048)
        base=83886080+c*4718592+(rank*64+local)*9216
        def fetch(slot):return struct.unpack_from('<768I',wire,base+3072*slot)
        def vword(k,g,i):
            return struct.unpack_from('<H',stimulus,(25165824 if not c else 58720256)+2*((8*k+g)*128+i))[0]
        pos=2*((40*r+h)*128+d)
        ctx=struct.unpack_from('<H',wire,pos)[0]
        need(ctx==struct.unpack_from('<H',wire,pos+41943040)[0],'plain/traced')
        out.append(point(r,h,d,fetch,vword,ctx))
    return dict(sites=out,acceptance=False,timing=False,mlx_trace=False)
