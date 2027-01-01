"""Offline source-only renderer. No build, registration, control or device access."""
from pathlib import Path
from hashlib import sha256
import runpy,textwrap

HERE=Path(__file__).resolve().parent
SVC=HERE.parent/'RelayService'
BASE='eb5e9bb8c5188de6ed7c5349543572963e07c9ab97d37ffffdc2571a2be661f3'
METAL="9360403e5e4b64d3561dd0702db1cda4796dd42e9a93bf7deabfe97c8598267b"
VLOAD='right[i] = V[row61*1024 + id*16 + x];'
EDGE='''if (!align_K && is_last_k && int(row61) >= lim_rows_k)
              right[i] = T(0);
            else
              '''+VLOAD

def need(ok,why):
    if not ok: raise ValueError(why)
def sha(b):return sha256(b).hexdigest()
def check(p,pin):
    need(p.resolve(strict=True)==p and p.is_file(),'path')
    raw=p.read_bytes()
    need(sha(raw)==pin,p.name)
    return raw.decode()
def base():
    path=SVC/'emit.py'
    check(path,'ec6f1d088cd20f16ff4ff363412e0dbd2c8917aa64f74407e80b45d09f3f6200')
    check(SVC/'service.mm','a2ef7d220bc0f12be39976f431e228ac824cfb6f407709b2f1af499cfacc638f')
    s=runpy.run_path(str(path))['attention']()
    need(sha(s.encode())==BASE,'emitted service')
    return s

def native():
    path=HERE.parent/'NativePV/align.py'
    check(path,'924bc2e7450250c6816250ec9eba2bffe53227acf60dab9c87c8f159a79d6be3')
    check(HERE.parent/'AttentionOwnership/layout.py',
          'ff62d302c0906ca42702564f02bb300ad6a7bd1812ffe93bf0af29f238d8df48')
    return runpy.run_path(str(path))

def coordinates():
    a=native()
    blob=a['wire']()
    a['validate'](blob)
    return blob

def parts():
    coordinates()
    path=HERE.parent/'NativePV/align.py'
    tail=check(path.with_name('pv.metal.in'),'4cb0a6332d88935564f734ee06579b92d200dda24e21fc817cb7898179eef5e0')
    pre=tail[:tail.index('    if (ready59) {')].replace('stile_t::NAXFrag_t::get_coord()','simd_coord')
    route=check(HERE/'shuffle.metal.in','5fae531ab2964c0c91b2d445ff9b94bf0095cdc48b8de70e70873edb28dd1bd0')
    route=route[route.index('const ushort d59'):]
    blocks=[]
    for i in (0,1):
        block='{\n  const thread auto& p = Stile.frag_at(0, '+str(i)+');\n  thread auto& a = left'+str(i)+';\n'
        blocks.append(textwrap.indent(block+textwrap.indent(route,'  ')+'}', '      '))
    update=check(HERE/'update.metal.in','f210e60444c040203e673d1317314ad9f69bbd40ec9e4828daa07c698bf0dc05')
    update=update.replace('@ROUTE@','\n'.join(blocks))
    end=check(HERE/'end.metal.in','2dfbecadd5e3f3247f8b3de21538a72e76850a9519b0e683d47c7f00d05e7df9')
    return pre,update,end

def splice(s,pre,update,end):
    need(sha(s.encode())==BASE,'original identity')
    decl='  otile_t Otile;\n\n  Otile.clear();'
    coord='  const short sn = simd_coord.x;'
    need(s.count(decl)==s.count(coord)==1 and s.count('    // Update O')==2,'scope')
    s=s.replace(decl,'  static_assert(TQ == 1 && TK == 2 && TV == 8, "fixed service");\n  float native61[4][16] = {};')
    s=s.replace(coord,coord+'\n'+pre)
    for load,stop in ((VLOAD,'  }\n  for (int kb = visible;'),(EDGE,'  }\n  // Normalize output')):
        start=s.index('    // Update O')
        finish=s.index(stop,start)
        old=s[start:finish]
        need(old.count('Vtile.load(')==1 and ('Vtile.load_rows(' in old)==(load==EDGE),'PV scope')
        s=s[:start]+update.replace('@VLOAD@',load)+s[finish:]
    start=s.index('  Otile.template row_bin_op<MulOp>(rcp);')
    finish=s.index('\n\nkernel void service_attention',start)
    return s[:start]+end+s[finish:]

def material():
    result=splice(base(),*parts()).encode()
    need(b'Otile' not in result and result.count(b'simd_all(mapped)')==1,'unexpected legacy carry')
    need(sha(result)==METAL,"integrated source drift")
    return result

def counters(q,k):
    need(type(q) is int and type(k) is int and 0<q<=k<=32704,'domain')
    visible=edge=0
    for start in range(0,q,64):
        end=min((start+64+k-q+31)//32,(k+31)//32)
        dense=min(end,(start+k-q)//32,k//32)
        visible+=dense
        edge+=end-dense
    groups=40*((q+63)//64)
    visits=40*(visible+edge)
    blocks=4*visits
    return dict(visible=visible*40,edge=edge*40,sg_blocks=blocks,pv=blocks*8,
                uint4_shuffles=blocks*4,votes=4*groups,simd_barriers=blocks,
                threadgroup_barriers=visits+groups,context_bf16=q*5120)
