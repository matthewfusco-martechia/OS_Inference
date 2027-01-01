"""Conditional arithmetic. The stage labels describe rounding hypotheses only."""
from pathlib import Path
from functools import lru_cache
from itertools import combinations
import runpy

MODES=('FFF','BFF','BBF','BBB')  # exp return, 1 + exp, 1 / denominator

def need(ok,msg):
    if not ok:raise ValueError(msg)

@lru_cache(maxsize=1)
def oracle():
    return runpy.run_path(str(Path(__file__).resolve().parent/'scalar.py'))

def at(w,fmt):
    # Permit +inf at the exponential and denominator. The reciprocal is then +0.
    if fmt=='F': return w
    q,r=divmod(w,65536)
    return (q+int(r>32768 or r==32768 and q%2))<<16

@lru_cache(maxsize=8192)
def reciprocal(mag,mode):
    c=oracle()
    exp=at(c['exp32'](mag),mode[0])
    if exp==0x7f800000: return 0
    n,d=c['ratio'](exp)
    denom=at(c['fp'](n+d,d),mode[1])
    if denom==0x7f800000: return 0
    n,d=c['ratio'](denom)
    return at(c['fp'](d,n),mode[2])

def stages(g,up,mode):
    """Return BF16 sigmoid, SiLU and product as unsigned bit patterns."""
    need(type(mode) is str and mode in MODES,'hypothesis')
    need(all(type(x) is int and 0<=x<=65535 and (x&0x7fff)<0x7f80 for x in (g,up)),'finite operands')
    c=oracle()
    e=reciprocal(g&0x7fff,mode)
    if g>0x8000: s=c['bf'](e)
    else:
        n,d=c['ratio'](e)
        s=c['bf'](c['fp'](d-n,d))
    a=c['mul'](g,s)
    return s,a,c['mul'](a,up)

def study():
    # Only differing magnitudes can affect a pair count. The skipped bands
    # saturate to exp32 = 1 or +inf, identical in every mode.
    c=oracle()
    pairs=list(combinations(MODES,2))
    out={a+'-'+b:dict(sigmoid=0,silu=0,role_grid_silu=0,example=None) for a,b in pairs}
    witness=None
    for mag in range(0x3301,0x42b2):
        for g in (mag,mag|0x8000):
            words={m:stages(g,0x3f80,m) for m in MODES}
            need(words['FFF']==c['stages'](g,0x3f80),'reference drift')
            grid=c['role_possible'](g)
            if grid and witness is None and len({w[1] for w in words.values()})==4:
                witness=(g,words)
            for a,b in pairs:
                counts=out[a+'-'+b]
                counts['sigmoid']+=int(words[a][0]!=words[b][0])
                if words[a][1]!=words[b][1]:
                    counts['silu']+=1
                    counts['role_grid_silu']+=int(grid)
                    if grid and counts['example'] is None and 0x3d00<=g<=0x4040:
                        counts['example']=(g,words[a][1],words[b][1])
    return out,witness
