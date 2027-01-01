"""One isolated arithmetic observer. Generates bytes in memory only."""
from hashlib import sha256
from pathlib import Path
import runpy, struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE='eb5e9bb8c5188de6ed7c5349543572963e07c9ab97d37ffffdc2571a2be661f3'
HELPER='6da6be0cc180cfb1faffa5d31147e73d31485e0c5d5bc6c83e0892bcb4b7d8b2'
INPUT='beaa80163302482afecb4587b429e562bf2650978afb54bdb3f94a938ca94ec8'
IDEAL='cc3a4926458510613a3441485730a54861b9a731a9ff276b85ac51798231896b'
HOST='69e2b90f6aead96e7b6b14cc97bb946c1e49dc3e6a5bac0dd049a5abecf4cdec'
METAL='a0261751ab649333037c3d1f243b45f1d8cbd66a8c01031826c0ec5feab33c3a'
HEADS=(0,4,5,39)
SIZE=1179648
TRACE=524288

def need(v,s):
    if not v: raise ValueError(s)

def sha(b): return sha256(b).hexdigest()

def checked(p,pin):
    need(p.resolve()==p and p.is_file(),'source path')
    b=p.read_bytes()
    need(sha(b)==pin,p.name)
    return b

def _sources():
    service=ROOT/'Research/RelayService'
    checked(service/'service.mm','a2ef7d220bc0f12be39976f431e228ac824cfb6f407709b2f1af499cfacc638f')
    checked(service/'emit.py','ec6f1d088cd20f16ff4ff363412e0dbd2c8917aa64f74407e80b45d09f3f6200')
    a=runpy.run_path(str(service/'emit.py'))['attention']()
    need(sha(a.encode())==BASE,'service attention')
    pos=a.index('METAL_FUNC static constexpr void mma(')
    need(sha(a[a.rindex('  template <',0,pos):a.index('\n  }',pos)+4].encode())==HELPER,'mma')
    qk=a[a.index('    // Do S = Q @ K.T'):a.index('    // Scale S')]
    pv=a[a.index('    // Do O = P @ V'):a.index('\n  }\n  for (int kb = visible;')]
    # Preserve the complete original call sites and barriers, add carry stores only.
    k='              metal::true_type{});'
    v='              metal::false_type{});'
    need(qk.count(k)==pv.count(v)==1 and 'Ktile.load(' in qk and 'Vtile.load(' in pv,'loop anchors')
    qk=qk.replace(k,k+'\n          Stile.store(trace + id*2048 + tm*32, 32);')
    pv=pv.replace(v,v+'''
          NAXTile<float, 1, 2> observed;
          observed.frag_at(0, 0) = Otile.frag_at(iq, id);
          observed.frag_at(0, 1) = Otile.frag_at(iq, id + 1);
          observed.store(trace + 16384 + ik*8192 + tm*128 + id*16, 128);''')
    extra=checked(HERE/'probe.metal.in','247e051ca7033f3c7ff89071eb83a72ca6d635d3c81692ba45d1cdf1a001295e').decode()
    shader=(a+extra.replace('@QK@',qk).replace('@PV@',pv)).encode()
    path=ROOT/'Research/OrderControl/compare.py'
    checked(path,'9ffab6405176576a4ce4b0541b7eb69b8d0b8e4bf4dbfbf81159b6cfcc749075')
    c=runpy.run_path(str(path))
    prior=c['_generate'](ROOT)
    need(sha(prior)==c['HOST'] and prior.count(b'static int capture()')==1,'host bindings')
    tail=checked(HERE/'observer.mm.in','0d5607e163749c8932dd0f8f75fa4fb9053330b6a71067bcef608d99abb00dd8')
    host=prior.split(b'static int capture()')[0]+tail.replace(b'@PIN@',','.join(map(str,bytes.fromhex(INPUT))).encode())
    return host,shader

def compose():
    host,metal=_sources()
    need(sha(host)==HOST and sha(metal)==METAL,'observer identity')
    return host,metal

COMPILED_HOST='f0f75db26212d9566b5fb76a4e733b38a0a054f6c4700445f19b28d09cdd9712'

def material():
    """Exact observer translation units used in the physical build."""
    host,shader=compose()
    # The one extra assertion consumes the reference shape constants under -Werror.
    anchor=b'    static_assert(std::endian'
    text=b'    static_assert(M==2048 && jobs[0].k==D && jobs[4].n==HIDDEN && S==32);\n'
    need(host.count(anchor)==1,'host anchor')
    src=host.replace(anchor,text+anchor)
    need(sha(src)==COMPILED_HOST,'host build identity')
    return src,shader

def _bf(x):
    w=struct.unpack('<I',struct.pack('<f',x))[0]
    return (w+32767+((w>>16)&1))>>16

def sample(i):
    i=(i^(i>>16))*0x7feb352d&0xffffffff
    i=(i^(i>>15))*0x846ca68b&0xffffffff
    return i^(i>>16)

def _make():
    q=bytearray(b'\xff'*(64*5120*2))
    k=bytearray(b'\xff'*(32*1024*2))
    v=bytearray(k)
    p=bytearray()
    trace=bytearray(TRACE)
    bfout=bytearray(q)
    def mat(dst,n,h,pitch,seed,span,scale):
        a=[]
        for i in range(n):
            offset=i*pitch+h*128
            row=[sample(seed+offset+t)%(span*2+1)-span for t in range(128)]
            struct.pack_into('<128H',dst,offset*2,*(_bf(z/scale) for z in row))
            a.append(row)
        return a
    for j,h in enumerate(HEADS):
        Q=mat(q,64,h,5120,11111,63,64)
        K=mat(k,32,h//5,1024,22222,63,64)
        V=mat(v,32,h//5,1024,33333,31,32)
        for r,row in enumerate(Q):
            # Exact positive dyadics with one unit entry per row, zeros beyond a triangle.
            prob=[0 if t>r else 8192 if t==r%32 else 1+sample(44444+h*2048+r*32+t)%8191 for t in range(32)]
            p.extend(struct.pack('<32f',*(z/8192 for z in prob)))
            for col,key in enumerate(K):
                acc=0
                for step in range(8):
                    acc+=sum(row[t]*key[t] for t in range(step*16,step*16+16))
                    struct.pack_into('<f',trace,4*(j*32768+step*2048+r*32+col),acc/4096)
            for col in range(128):
                acc=0
                for step in range(2):
                    acc+=sum(prob[t]*V[t][col] for t in range(step*16,step*16+16))
                    struct.pack_into('<f',trace,4*(j*32768+16384+step*8192+r*128+col),acc/262144)
                struct.pack_into('<H',bfout,2*(r*5120+h*128+col),_bf(acc/262144))
    return bytes(q+k+v+p),bytes(trace+bfout)

def fixture():
    data,ideal=_make()
    need(len(data)==819200 and sha(data)==INPUT and len(ideal)==SIZE and sha(ideal)==IDEAL,'arithmetic identity')
    return data,ideal

def score(raw):
    need(type(raw) is bytes and len(raw)==SIZE,'complete bare output')
    _,ideal=fixture()
    counts=dict(qk=0,pv=0,bf16=0,poison=0)
    first=None
    for fmt,start,end in [('<I',0,TRACE),('<H',TRACE,SIZE)]:
        for i,((a,),(b,)) in enumerate(zip(struct.iter_unpack(fmt,raw[start:end]),struct.iter_unpack(fmt,ideal[start:end]),strict=True)):
            if a==b: continue
            if not start:
                j,t=divmod(i,32768)
                head=HEADS[j]
                if t<16384: label='qk'; step,t=divmod(t,2048); r,col=divmod(t,32)
                else: label='pv'; step,t=divmod(t-16384,8192); r,col=divmod(t,128)
            else:
                r,t=divmod(i,5120)
                head,col=divmod(t,128)
                label='bf16' if head in HEADS else 'poison'
                step=None
            counts[label]+=1
            if first is None:
                first=dict(stage=label,head=head,row=r,column=col,panel=step,expected=b,observed=a)
    return dict(exact=not any(counts.values()),sha256=sha(raw),different=counts,first=first,
                causal_verified=False,service_verified=False,timing=False)

def require_exact(raw):
    result=score(raw)
    need(result['exact'] is True,'attention fragments differ')
    return result
