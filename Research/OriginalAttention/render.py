"""Frozen comparison only. In-memory reconstruction from pinned public sources."""
from hashlib import sha256
from pathlib import Path
import runpy
ROOT=Path(__file__).resolve().parents[1]
STIMULUS='8591440d593bafbecab004179006a3e1eb574ab5726704cdddf27eb6472fe111'
PLAIN='eb5e9bb8c5188de6ed7c5349543572963e07c9ab97d37ffffdc2571a2be661f3'
HEADS=(21,32,9,4)
HOST='0f2cddef2c5aacaa8775f2897a5d07893f8a1f956558948ad6c6f647ce292c80'
METAL='39f2d4018dee41df37d6a080926fffafccbb67802a01d14c544ebc7cb97889ed'
def sha(b):return sha256(b).hexdigest()
def need(x,msg):
    if not x:raise ValueError(msg)
def source(name,pin):
    p=ROOT/name
    need(p.resolve(strict=True)==p and sha(p.read_bytes())==pin,name)
    return runpy.run_path(str(p))

def originals():
    a=source('RelayService/emit.py','ec6f1d088cd20f16ff4ff363412e0dbd2c8917aa64f74407e80b45d09f3f6200')
    b=a['attention']().encode()
    need(sha(b)==PLAIN,'original attention')
    w=source('CausalPV/witness.py','c54c1961079bd7ed5ddd10483ff5cdbf0f115f96517c269c7d77b3b7e32e6de9')
    h=w['host']()
    need(sha(h)=='ec71fc0edf68ce67d6ce959354daa241058ba7f22d84270c1c2406f4515e82ac','host')
    return h,b,w

def repin(h,old):
    def pin(s):return b','.join(str(x).encode() for x in bytes.fromhex(s))
    x,y=pin(old),pin(STIMULUS)
    need(h.count(x)==1 and y not in h,'old pin')
    t=h.replace(x,y)
    need(t.replace(y,x)==h,'pin reversal')
    return t

def output(offset,carry=False,last=False):
    # The relaxed fragment is 2 rows x 4 columns per lane, eight
    # adjacent 16-column fragments. Each mma updates id and id+1.
    need(not (carry and last),'slot')
    return """
    if (@FLAG@) {
      for (short j130 = 0; j130 < @COUNT@; ++j130) {
        const short strip130 = @STRIP@;
        for (short i130 = 0; i130 < 8; ++i130) {
          const uint x130 = 16u*strip130 + sn + (i130 & 3);
          const uint y130 = sm + 8u*(i130 >> 2);
          device uint* r130 = sink62 + base62 + y130*2304u + @SLOT@;
          @RCP@
          r130[@OFFSET@ + x130] = as_type<uint>(Otile.frag_at(0,strip130)[i130]);
        }
      }
    }
""".replace('@FLAG@','tile62' if last else 'sample62').replace('@COUNT@','2' if carry else '8').replace(
        '@STRIP@','id + j130' if carry else 'j130').replace('@SLOT@','1536u' if last else 'uint(slot62)*768u').replace(
        '@RCP@','if (x130 == 0) r130[14] = as_type<uint>(rcp[i130 >> 2]);' if last else '').replace(
        '@OFFSET@',str(offset)+'u'+(' + 128u*ik' if carry else ''))

def instrument(base,w):
    need(sha(base)==PLAIN,'plain')
    s=base.decode()
    t=s[s.index('template <typename T>\nMETAL_FUNC void oscilla_q_resident('):]
    original=t
    edits=[]
    def patch(a,b,n):
        nonlocal t
        need(t.count(a)==n and b not in t,a)
        edits.append((a,b,n))
        t=t.replace(a,b)
    def after(a,b,n=2):patch(a,a+b,n)
    patch('oscilla_q_resident','oscilla_record62',2)
    patch('service_attention','witness62',1)
    patch('uint simd_group_id) {','uint simd_group_id, device uint* sink62) {',1)
    after('constant uint& length [[buffer(5)]],',' device uint* sink62 [[buffer(6)]],',1)
    patch('strides,tid,sg);','strides,tid,sg,sink62);',1)
    init=w['INIT'].replace('tid.y == 0 ? 0u : tid.y == 4 ? 1u : tid.y == 5 ? 2u : tid.y == 39 ? 3u',
                          'tid.y == 21 ? 0u : tid.y == 32 ? 1u : tid.y == 9 ? 2u : tid.y == 4 ? 3u')
    need(init!=w['INIT'],'head routing')
    after('const int visible = min(kb_lim, min(kb_min_causal, NK_aligned));',init,1)
    after('const device T* V = denseV + kb * BK * 1024 + head * BV;',w['SLOT']+w['HEADER'])
    after('Stile.elems()[ii] *= float(scale2);\n    }',w['logits'](16))
    patch('    // Do softmax',w['logits'](48)+'    // Do softmax',2)
    a='    Stile.template row_reduce<SumOp>(sum_score);'
    patch(a,w['AFTER_SCALE']+a+w['AFTER_SUM']+w['logits'](80)+output(112),2)
    after('Otile.template row_bin_op<MulOp>(factor);',output(240))
    after('Vtile.frag_at(0, 1),\n              metal::false_type{});',output(368,carry=True))
    after('Otile.template row_bin_op<MulOp>(rcp);',output(624,last=True),1)
    inverse=t
    for old,new,n in reversed(edits):
        need(inverse.count(new)==n,'trace scope')
        inverse=inverse.replace(new,old)
    need(inverse==original,'arithmetic drift')
    return base+b'\n'+t.encode()

def material():
    host,b,w=originals()
    h=repin(host,w['INPUT'])
    shader=instrument(b,w)
    need(sha(h)==HOST and sha(shader)==METAL,'identity')
    return h,shader
