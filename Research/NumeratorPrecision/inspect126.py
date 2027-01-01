"""Diagnostic supplement to 125. No files, executable actions or approval."""
from fractions import Fraction as F
from hashlib import sha256
from struct import unpack_from

HEADS=(0,4,5,39)
MODES=('rtz','half','full')
Q=2048*40*128*2
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return sha256(b).hexdigest()

def read(n,width=23):
    need(type(n) is int and 0<=n<1<<(width+9),'word')
    e=n>>width&255
    need(e!=255,'nonfinite')
    m=(n&((1<<width)-1))|((e!=0)<<width)
    return (-1 if n>>(width+8) else 1)*m*F(2)**(max(1,e)-127-width)

def rn(x,width=23,ebits=8,negative_zero=False):
    # Exact nearest-even binary quantization with gradual underflow.
    sign=int(x<0 or (not x and negative_zero))<<(width+ebits)
    if not x:return sign
    x=abs(F(x))
    bias=(1<<(ebits-1))-1
    e=x.numerator.bit_length()-x.denominator.bit_length()
    e=max(1-bias,e-int(x<F(2)**e))
    m=round(x*F(2)**(width-e))
    mag=((e+bias-1)<<width)+m
    need(mag<((1<<ebits)-1)<<width,'overflow')
    return sign|mag

def half(x):
    h=rn(x,10,5)
    e=h>>10&31
    return (-1 if h>>15 else 1)*((h&1023)+(1024 if e else 0))*F(2)**(max(e,1)-25)

def setup(p):
    full=tuple(map(read,p))
    need(len(p)==2 and max(full)==1 and min(full)>=0 and all(x<0x80000000 for x in p),'P')
    den=rn(sum(full))
    reciprocal=rn(1/read(den))
    weights=dict(rtz=tuple(read((n//8192)*8192) for n in p),half=tuple(map(half,full)),full=full)
    return weights,den,reciprocal

def predict(weights,v,rcp):
    a,b=(read(n,7) for n in v)
    outputs={}
    for name,(x,y) in weights.items():
        # +0 initial carry. Exact cancellation yields +0. A negative tiny
        # nonzero sum may round to -0, whose sign survives normalization.
        carry=rn(a*x+b*y)
        norm=rn(read(carry)*read(rcp),negative_zero=carry==0x80000000)
        outputs[name]=(carry,rn(read(norm),7,negative_zero=norm==0x80000000))
    return outputs

def row(h,s,t,v0,v1,out,stock=None):
    need(h in HEADS and len(s)==len(t)==768 and len(v0)==len(v1)==len(out)==128,'shape')
    need(stock is None or len(stock)==128,'reference')
    for slot,u in enumerate((s,t),1):
        need(tuple(u[:8])==(0x61363257,0,1,h,(slot-1)*32,1,slot,h//5),'row identity')
        need(not any(u[82 if slot==1 else 80:112]),'masked probabilities')
    need(s[13]==t[13] and t[10]==0x3f800000,'last slab')
    p=tuple(s[80:82])
    weights,den,rcp=setup(p)
    disagreement={k:0 for k in MODES}
    stock_diff={k:0 for k in MODES} if stock is not None else None
    separate=0
    first=None
    first_div=None
    carries=[0]*4
    for i in range(128):
        need(rn(read(t[624+i]),7,negative_zero=t[624+i]==0x80000000)==out[i],'trace output')
        guesses=predict(weights,(v0[i],v1[i]),rcp)
        codes={key:x[1] for key,x in guesses.items()}
        for k in MODES:
            disagreement[k]+=codes[k]!=out[i]
            if stock is not None:stock_diff[k]+=codes[k]!=stock[i]
        for j,z in enumerate((s[368+i],s[496+i],t[368+i],t[496+i])):
            carries[j]+=z!=guesses['rtz'][0]
        if codes['rtz']!=codes['full'] and first_div is None:first_div=i
        if len(set(codes.values()))==3:
            separate+=1
            if first is None:
                first=dict(head=h,channel=i,p=p,words=codes,observed=out[i],
                           stock=None if stock is None else stock[i],
                           matched=[k for k in MODES if codes[k]==out[i]])
    return dict(head=h,triple=separate,first=first,first_rtz_full=first_div,
                differences=disagreement,stock_differences=stock_diff,rtz_carry_differences=carries,
                denominator=den,reciprocal=rcp,den_equal=den==s[13],rcp_equal=rcp==t[14])

def cross(x,y):
    need((x['head'],x['denominator'],x['reciprocal'])==(y['head'],y['denominator_cpu'],y['reciprocal_cpu']),'125 metadata')
    return (x['differences']['rtz']==y['rtz_bf16']['count'] and
            x['differences']['full']==y['full_bf16']['count'] and
            x['first_rtz_full']==y['distinguish']['first'] and
            x['rtz_carry_differences']==[y[n]['count'] for n in ('k16','k32','trailing16','trailing32')])

def inspect(wire,stimulus,*,review125,stock0=None):
    need(type(wire) is bytes and len(wire)==93323264 and sha(wire)==review125['output_sha'],'wire')
    need(type(stimulus) is bytes and len(stimulus)==67108864 and sha(stimulus)==review125['input_sha'],'stimulus')
    if stock0 is not None:
        need(type(stock0) is bytes or (type(stock0) is memoryview and type(stock0.obj) is bytes
            and stock0.format=='B' and stock0.ndim==1 and stock0.c_contiguous),'stock type')
        need(len(stock0)==Q and sha(stock0)==review125['stock'][0]['reference'],'stock')
    rows=[]
    for j,h in enumerate(HEADS):
        trace=4*Q+((j*64+1)*3+1)*3072
        ctx=(40+h)*256
        v=2048*(40+8)*256+(h//5)*256
        def values(b,pos):return unpack_from('<128H',b,pos)
        out=values(wire,ctx)
        need(out==values(wire,2*Q+ctx),'linked context')
        z=row(h,unpack_from('<768I',wire,trace),unpack_from('<768I',wire,trace+3072),
              values(stimulus,v),values(stimulus,v+2048),out,None if stock0 is None else values(stock0,ctx))
        z['consistent125']=cross(z,review125['two_key'][j])
        rows.append(z)
    witness=next((z['first'] for z in rows if z['first'] is not None),None)
    return dict(row=1,channels=512,first=witness,ambiguous=witness is None,
                rows=rows,acceptance=False,mlx_trace=False,timing=False)
