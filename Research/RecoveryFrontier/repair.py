"""No launch. One exact prompt V correction per affine64 group, decode reads only."""
from hashlib import sha256
from pathlib import Path
import json
import math
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REVIEW=ROOT/"Review"
N,PITCH,LAYERS,HEADS=32704,33792,40,8
STEP_BYTES=LAYERS*HEADS*8
PAGE=16384
CAP=2560<<20


def need(ok,why):
    if not ok:
        raise ValueError(why)


def read(p,h):
    need(p.resolve(strict=True)==p and p.is_file(),"source")
    b=p.read_bytes()
    need(sha256(b).hexdigest()==h,"pin")
    return b


def helper(p,h):
    read(p,h)
    return runpy.run_path(str(p))


F=helper(REVIEW/"Research/ProjectRecoveryCriteria/fit.py",
         "86f1d2f983e3c769165f4c9cc3fa4dd0457fcfd29b5edc7e65d982e5d80facfa")
P=helper(ROOT/"Research/ValuePhases/diagnostic.py",
         "b0605779223f21fc93245ebb2368f9e8773b48fe7acba513ee04aa22cfb4275b")
M=F["pinned"]("ProjectG32Metal/probe.py",F["PACKER"])
f32,bf,widen=F["f32"],F["bf"],F["read"]


def source():
    metal=read(REVIEW/"Sources/OscillaEngine/Metal/LongContext.hpp",
               "7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c")
    s=read(REVIEW/"Research/ProjectSelective/stage.py",
           "43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883")
    need(b"uint halfHead = 2 * index + lane / 16;" in metal
         and b"float4 val = osc_unpack4(vc, vs, vb, index, lane);" in metal.split(
             b"kernel void osc_cache_attention4_gqa5(")[1]
         and b"write(values, 3, V_WIDTH)" in s and b'"k32":(32,64)' in s,"V64 layout")


def normal(w):
    x=widen(w)
    need(not 0<(w&0x7fff)<128,"subnormal")
    return x


def pack64(words):
    """Scalar stimulus model. A physical writer must take actual MLX fields as inputs."""
    need(len(words)==64,"source width")
    x=list(map(normal,words))
    lo,hi=min(x),max(0.,max(x))
    ascending=abs(lo)>abs(hi)
    step=max(f32(f32(hi-lo)/15),f32(1e-7))*(1 if ascending else -1)
    edge=lo if ascending else hi
    z=M["nearest"](f32(edge/step))
    delta,origin=(f32(edge/z),edge) if z else (step,0.)
    levels=[min(15,max(0,M["nearest"](f32(f32(v-origin)/delta)))) for v in x]
    data=[sum(levels[i+k]<<(4*k) for k in range(8)) for i in range(0,64,8)]
    return data,bf(delta),bf(origin)


def native(packed):
    codes,scale,bias=packed
    need(len(codes)==8,"field width")
    a,b=normal(scale),normal(bias)
    need(a!=0,"zero scale")
    values=[f32(f32(q*a)+b) for q in F["unpack"](codes[:4])+F["unpack"](codes[4:])]
    need(all(math.isfinite(v) for v in values),"range")
    return values


def select(words,packed):
    """Stable lowest-index maximum on FP32 absolute error. A zero entry leaves all lanes alone."""
    base=native(packed)
    residual=[abs(f32(normal(w)-x)) for w,x in zip(words,base,strict=True)]
    j=max(range(64),key=residual.__getitem__)
    return (1<<31)|(j<<16)|words[j] if residual[j] else 0


def apply(packed,entry,mode):
    need(mode in ("reference","shadow","change","observed"),"role")
    need(type(entry) is int and 0<=entry<2**32 and (entry==0 or entry>>22==512),"word")
    val=native(packed)
    if entry:
        x=normal(entry&65535)
        if mode in ("change","observed"):
            val[(entry>>16)&63]=x
    return val


def verify(words,packed,entry):
    need(entry==select(words,packed),"wrong adaptive write")
    x,y=apply(packed,entry,"shadow"),apply(packed,entry,"change")
    need(x==apply(packed,0,"reference") and y==apply(packed,entry,"observed"),"observation")
    for j,(a,b,v) in enumerate(zip(x,y,map(normal,words),strict=True)):
        need(abs(b-v)<=abs(a-v) and (a==b or b==v),"wrong read")
    need(sum(a!=b for a,b in zip(x,y))==int(bool(entry)),"changed count")
    return x,y


def offset(layer,head,t,lane):
    need(all(type(v) is int and 0<=v<n for v,n in
             ((layer,LAYERS),(head,HEADS),(t,N),(lane,32))),"prompt operand only")
    return (((layer*HEADS+head)*PITCH+t)*2+lane//16)*4


def charge(overlap=2,extra=0):
    """Conditional accounting floor. Neither overlap nor direct allocation size is observed."""
    need(type(overlap) is int and 1<=overlap<=3 and type(extra) is int and extra>=0,"charge")
    page=lambda n:(n+PAGE-1)//PAGE*PAGE
    p=P["budget"](64)["parts"]
    working=max(p["layer_workspace"]+p["temporary_value"],
                overlap*(2*PITCH*8*128*4+2*PITCH*48640//40+page(2044*8*128*4)))
    # Repeat stock native allocation constants from CastObserver and round individually.
    read(ROOT/"Research/CastObserver/review.py","1369defddb18ddc70eb29d66ad5c8a6fcd202c4d87792529a3dbfe33a494ee6f")
    buffers=(10240,)*4+(10240,2048,10240,2048,2048)+(10240,)*4+(34816,)*3+(
              10240,303872,2*5120*1024,4*40*1024,4*40*1024,3*256,12,12,256)
    native=sum(map(page,buffers))
    need(native==11567104,"native floor")
    base=p["prompt"]+p["tail"]+p["future_reserve"]+p["guards"]+working+native+262144
    # Two live verification windows. Each budgets source + three packed V planes + correction.
    verification=2*sum(page(2044*8*w) for w in (256,64,4,4,8))
    parts=dict(stock=base,prompt_side=PITCH*STEP_BYTES,extra_reserve=2560*STEP_BYTES,
               verification=verification,witness=1<<20,extra=page(extra))
    total=sum(parts.values())
    need(all(v%PAGE==0 for v in parts.values()),"alignment")
    return dict(parts=parts,modeled=total,headroom=CAP-total,fits=total<=CAP,transient_proven=False)


def falsify():
    source()
    # Reuse the 160 artificial 32-wide stimuli in fixed pairs. No access to activation data.
    stimuli=list(F["synthetic"]())
    need(len(stimuli)==160,"fixture drift")
    original=repaired=0.
    changed=0
    for i,words in enumerate(stimuli):
        a,s,b,_=M["oracle"](words)
        need(pack64(words*2)==(a*2,s,b),"scalar convention")
        if i%2:
            x=stimuli[i-1]+words
            packed=pack64(x)
            entry=select(x,packed)
            old,new=verify(x,packed,entry)
            original+=sum((v-normal(w))**2 for w,v in zip(x,old))
            repaired+=sum((v-normal(w))**2 for w,v in zip(x,new))
            changed+=int(bool(entry))
    # Fixed zero logits imply 1/2 per row. A correction on row 1 breaks equal opposite errors.
    rows=[[.25,0.,15.]+[0.]*61,[.75,.5,15.]+[0.]*61]
    first=[]
    for x in rows:
        src=list(map(bf,x))
        fields=pack64(src)
        first.append([v[0] for v in verify(src,fields,select(src,fields))])
    mean=[sum(pair)/2 for pair in zip(*first)]
    need(mean==[.5,.625] and original>repaired>0,"expected cancellation counterexample")
    return dict(synthetic_groups=80,changed_groups=changed,coordinates=5120,
                relative_squared_error_reduction=1-repaired/original,
                equal_weight_output=dict(target=.5,stock=mean[0],change=mean[1]),
                logical_corrections=N*LAYERS*HEADS*2,logical_active_bytes=N*STEP_BYTES,
                additional_operand_bytes_per_63_steps=N*STEP_BYTES*63,
                charge_by_concurrent_layers={str(i):charge(i) for i in (1,2,3)},
                measured_quality=None,measured_peak=None,launch_allowed=False)


if __name__=="__main__":
    print(json.dumps(falsify(),indent=2,sort_keys=True))
