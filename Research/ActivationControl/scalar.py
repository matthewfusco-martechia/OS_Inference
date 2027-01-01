"""Scalar FP32 reference with BF16 casts and source checks. No device execution."""
from decimal import Decimal, localcontext, Context, ROUND_HALF_EVEN
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[2]
LIB='e23e801e6519dc62baed1a73bb9682b14d0ce6dd33832b99de445104fbe66fe4'
SRC='Review/scripts/first_read/'
GEN='Research/RelayRoles/control.py'
PINS={GEN:'f440d174ec294b07b3dcd565e1a8f95402f68f628fe661575c6a9dab826e1d6c',
      'Research/RelayRoles/fixture.hpp':'56f4ae9702b089cdf0756540ef2be0440668466f2b011a9fd53530da067ecb84',
      SRC+'M5UnifiedFFN.swift':'df6a0d6ea03922e6e4c0d502afd1227db7da6f1d55a2678d6e1e49dd9ccd04bf',
      SRC+'M5Unified.swift':'db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0',
      SRC+'m5_unified_fusion_source.py':'113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f'}

def sha(b): return sha256(b).hexdigest()
def need(ok,msg):
    if not ok: raise ValueError(msg)

def audit(root=ROOT):
    files={}
    for name,pin in PINS.items():
        path=root/name
        need(path.resolve()==path and path.is_file(),name)
        data=path.read_bytes()
        need(sha(data)==pin,name)
        files[name]=data.decode()
    source=runpy.run_path(str(root/GEN))['source']()
    need(sha(source.encode())=='cc1e2062cdc18272974f6470f3ce9cb6decb481cd655f248d65b2638ccbc8dca','generated control')
    need('compiledSiluProduct(gate, up)' in files[SRC+'M5Unified.swift'],'reader')
    for s,x,t,e in [(files[SRC+'M5UnifiedFFN.swift'],'x','bfloat16_t','y'),
                    (files[SRC+'m5_unified_fusion_source.py'],'g','bfloat16_t','e'),
                    (source,'g','bfloat','e')]:
        arg='float(g)' if t=='bfloat' else x
        choice=f'({x} < 0) ? {e} : 1 - {e}'
        if t=='bfloat': choice='bfloat('+choice+')'
        expr=[f'const auto {e} = 1 / (1 + metal::precise::exp(metal::abs({arg})));',
              f'const {t} s = {choice};',f'const {t} activated = {x} * s;', 'activated * u;' if t!='bfloat' else 'activated*u;']
        need(all(s.count(v)==1 for v in expr) and [s.index(v) for v in expr]==sorted(s.index(v) for v in expr),'stages')
    return {'registered_exp_argument':'float(g)','frozen_exp_argument':'BF16','reader_equivalence':'unverified'}

def rne(n,d):
    q,r=divmod(n,d)
    return q+int(r*2>d or (r*2==d and q&1))

def fp(n,d=1):
    """Round a nonnegative rational to binary32, gradual underflow."""
    if n==0: return 0
    e=n.bit_length()-d.bit_length()
    if n<<max(-e,0)<d<<max(e,0): e-=1
    e=max(-126,e)
    m=rne(n<<max(23-e,0),d<<max(e-23,0))
    return min(0x7f800000,((e+126)<<23)+m)

def ratio(w):
    e=w>>23
    need(0<=w<0x7f800000,'nonfinite')
    m=(w&0x7fffff)+(0x800000 if e else 0)
    power=max(e,1)-150
    return m<<max(power,0),1<<max(-power,0)

def bf(w):
    q=rne(w,65536)
    need(q<0x7f80,'BF16 overflow')
    return q

def mul(a,b):
    an,ad=ratio((a&0x7fff)<<16)
    bn,bd=ratio((b&0x7fff)<<16)
    return ((a^b)&0x8000)|bf(fp(an*bn,ad*bd))

@lru_cache(maxsize=5000)
def exp32(mag):
    need(0<=mag<0x7f80,'gate')
    if mag<=0x3300: return 0x3f800000  # exp(2^-25) < 1+2^-24
    if mag>=0x42b2: return 0x7f800000  # exp(89) > 2^128
    n,d=ratio(mag<<16)
    with localcontext(Context(prec=55,rounding=ROUND_HALF_EVEN)) as c:
        x=Decimal(n)/Decimal(d)
        need(x.as_integer_ratio()[0]*d==x.as_integer_ratio()[1]*n,'decimal input')
        y=x.exp(context=c)
        lo=fp(*y.next_minus().as_integer_ratio())
        hi=fp(*y.next_plus().as_integer_ratio())
        need(lo==hi,'unresolved exp rounding')
        return lo

def sigmoid(g):
    mag=g&0x7fff
    if mag<=0x3300: return 0x3f00
    if mag>=0x42b2: return 0 if g&0x8000 else 0x3f80
    x=exp32(mag)
    if x==0x7f800000: e=0
    else:
        n,d=ratio(x)
        top,bottom=ratio(fp(n+d,d))
        e=fp(bottom,top)
    if g&0x8000: return bf(e)
    n,d=ratio(e)
    return bf(fp(d-n,d))

def stages(g,u):
    need(all(type(v) is int and 0<=v<=65535 and v&0x7fff<0x7f80 for v in (g,u)),'BF16 inputs')
    s=sigmoid(g)
    a=mul(g,s)
    return s,a,mul(a,u)


def role_possible(g):
    """Necessary grid and size constraints under ordinary FP32 reduction. Reachability is unproven."""
    need(type(g) is int and 0<=g<65536 and (g&0x7f80)!=0x7f80,'finite BF16')
    n,d=ratio((g&0x7fff)<<16)
    return n<=144*d and (n<<23)%d==0
