"""Offline reconstruction of the isolated source change. No file output or launch operations."""
from hashlib import sha256
from pathlib import Path
import re, runpy

W=Path(__file__).resolve().parent.parent/'CausalPV/witness.py'
BASE='2fd9aeb528c9bab8771579a724c1a90884f87ae72d2b3f89ec86099f20dc2e33'
HOST='ec71fc0edf68ce67d6ce959354daa241058ba7f22d84270c1c2406f4515e82ac'
OLD='6d38131a084a8a45fdecb9e6da13655e84482d0cded76353f8f77d523f8a85ed'
NEW='fc8294f6c9233ea569a62755b9f6eba902b5568229e011273ce12ea411bd5ec9'
MODE='frozen-117-layer0-119-numerator-only-diagnostic'
def sha(b):return sha256(b).hexdigest()
def need(ok,why):
    if not ok:raise ValueError(why)
def base():
    need(sha(W.read_bytes())=='c54c1961079bd7ed5ddd10483ff5cdbf0f115f96517c269c7d77b3b7e32e6de9','renderer')
    host,s=runpy.run_path(str(W))['material']()
    need(sha(s)==BASE and sha(host)==HOST,'strict source')
    return host,s

# Keep the full-width Stile (including the trace) untouched. Mask only
# the private shuffled words that populate the two strict P input panels.
def _change(s,reverse=False):
    for name,expr in [(b'first59',b'v59 : u59'),(b'second59',b'u59 : v59')]:
        left=b'const uint4 '+name+b' = '
        body=b'(d59 & 1) ? '+expr
        old=left+body+b';'
        new=left+b'('+body+b') & uint4(0xffffe000u);'
        a,b=(new,old) if reverse else (old,new)
        need(s.count(a)==8 and b not in s,'shuffle ownership')
        s=s.replace(a,b)
    return s
def recover(s):
    need(type(s) is bytes and sha(s)==NEW,'overlay')
    original=_change(s,True)
    need(sha(original)==BASE,'inverse')
    return original

def material(input_sha,*,mode):
    need(mode==MODE,'diagnostic only')
    need(type(input_sha) is str and re.fullmatch('[a-f0-9]{64}',input_sha) and
         input_sha not in (OLD,'0'*64,sha(b'')),'fresh dense binding')
    host,s=base()
    shader=_change(s)
    need(recover(shader)==s,'reversible')
    def pin(h):return b','.join(str(x).encode() for x in bytes.fromhex(h))
    need(host.count(pin(OLD))==1,'host binding')
    updated=host.replace(pin(OLD),pin(input_sha))
    need(updated.count(pin(input_sha))==1 and updated.replace(pin(input_sha),pin(OLD))==host,'host inverse')
    return updated,shader

def classify(wire,*,stock_ctx_sha,strict_ctx_sha):
    """Caller must authenticate outputs, independently bind operands, and review trace separately."""
    def pins(pair):
        return type(pair) is tuple and len(pair)==2 and all(type(h) is str and
            re.fullmatch('[a-f0-9]{64}',h) and h not in ('0'*64,sha(b'')) for h in pair)
    need(pins(stock_ctx_sha) and pins(strict_ctx_sha) and all(a!=b for a,b in zip(stock_ctx_sha,strict_ctx_sha)),'non-discriminating')
    need(type(wire) is bytes and len(wire)==93323264,'wire')
    view=memoryview(wire)
    contexts=tuple(sha(view[i*20971520:(i+1)*20971520]) for i in range(4))
    return dict(plain=contexts[:2],observed=contexts[2:],trace=sha(view[83886080:]),
                matched=contexts==stock_ctx_sha*2,strict_qualified=False,timing=False,
                service_qualified=False,trace_verified=False)
