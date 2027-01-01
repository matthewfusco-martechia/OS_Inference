"""Reconstruct the plain and observed online attention sources in memory."""
from pathlib import Path
from hashlib import sha256
import runpy
HERE=Path(__file__).resolve().parent
BASE='9360403e5e4b64d3561dd0702db1cda4796dd42e9a93bf7deabfe97c8598267b'
INPUT='6d38131a084a8a45fdecb9e6da13655e84482d0cded76353f8f77d523f8a85ed'
N=67108864
CTX=2048*5120*2
TRACE=2*4*64*3*768*4
SIZE=4*CTX+2*TRACE
PEAK=N+SIZE+12*512

def need(ok,label):
    if not ok:raise ValueError(label)
def sha(b):return sha256(b).hexdigest()
def pinned(path,pin):
    need(path.resolve(strict=True)==path and path.is_file(),'source path')
    raw=path.read_bytes()
    need(sha(raw)==pin,path.name)
    return raw
def source(path,pin):
    pinned(path,pin)
    return runpy.run_path(str(path))
def plain():
    b=source(HERE/'online.py','b5d5992aaa2e9c01fc879b27c4b6d2be4edc3ae3b5c790ff9147963d4529d71b')['material']()
    need(sha(b)==BASE,'service')
    return b

INIT="""
  const uint head62 = tid.y == 0 ? 0u : tid.y == 4 ? 1u : tid.y == 5 ? 2u : tid.y == 39 ? 3u : 4u;
  const bool tile62 = (tid.x == 0u || tid.x == 31u) && head62 < 4u;
  const uint base62 = (((tid.x == 0u ? 0u : 4u) + head62)*64u + tm)*2304u;
"""
SLOT="""
    const int slot62 = kb - visible + 1;
    const bool sample62 = tile62 && slot62 >= 0 && slot62 < 3;
"""
HEADER="""
    if (sample62 && sn == 0) {
      for (short row62 = 0; row62 < 2; ++row62) {
        const uint y62 = sm + 8*row62;
        device uint* rec62 = sink62 + base62 + y62*2304u + uint(slot62)*768u;
        rec62[0] = 0x61363257u;
        rec62[1] = uint(qL_off / 2048);
        rec62[2] = tid.x*64u + uint(qL_off) + tm + y62;
        rec62[3] = tid.y;
        rec62[4] = uint(kb*32);
        rec62[5] = uint(kb >= visible);
        rec62[6] = uint(slot62);
        rec62[7] = uint(head);
        rec62[8] = as_type<uint>(max_score[row62]);
        rec62[11] = as_type<uint>(sum_score[row62]);
        rec62[15] = as_type<uint>(float(scale2));
      }
    }
"""
def logits(index):
    return """
    if (sample62) {
      for (short p62 = 0; p62 < 2; ++p62)
        for (short i62 = 0; i62 < 8; ++i62) {
          const uint y62 = sm + (i62 >> 2)*8;
          const uint x62 = sn + 16*p62 + (i62 & 3);
          sink62[base62 + 2304u*y62 + uint(slot62)*768u + @INDEX@ + x62] =
              as_type<uint>(Stile.frag_at(0,p62)[i62]);
        }
    }
""".replace('@INDEX@',str(index)+'u')
def scaled(index):
    return """
    if (sample62) {
      for (short strip62 = 0; strip62 < 4; ++strip62)
        for (short i62 = 0; i62 < 16; ++i62) {
          const uint x62 = x59 + (i62 & 1) + 8u*((i62 >> 1) & 3) + 32u*strip62;
          const uint y62 = y59 + 8u*(i62 >> 3);
          sink62[base62 + 2304u*y62 + uint(slot62)*768u + @INDEX@ + x62] =
              as_type<uint>(native61[strip62][i62]);
        }
    }
""".replace('@INDEX@',str(index)+'u')
AFTER_SCALE="""
    if (sample62 && sn == 0) {
      for (short row62 = 0; row62 < 2; ++row62) {
        device uint* rec62 = sink62 + base62 + (sm+8*row62)*2304u + uint(slot62)*768u;
        rec62[9] = as_type<uint>(new_max[row62]);
        rec62[10] = as_type<uint>(factor[row62]);
        rec62[12] = as_type<uint>(sum_score[row62]);
      }
    }
"""
AFTER_SUM="""
    if (sample62 && sn == 0) {
      for (short row62 = 0; row62 < 2; ++row62)
        sink62[base62 + (sm+8*row62)*2304u + uint(slot62)*768u + 13u] =
            as_type<uint>(sum_score[row62]);
    }
"""
CARRY="""
          if (sample62) {
            for (short i62 = 0; i62 < 16; ++i62) {
              const uint x62 = x59 + (i62 & 1) + 8u*((i62 >> 1) & 3) + 16u*id;
              const uint y62 = y59 + 8u*(i62 >> 3);
              sink62[base62 + 2304u*y62 + uint(slot62)*768u + 368u + 128u*ik + x62] =
                  as_type<uint>(float(carry[i62]));
            }
          }
"""
FINAL="""
          if (tile62) {
            device uint* rec62 = sink62 + base62 + 2304u*y + 1536u;
            if (id == 0 && x == 0) rec62[14] = as_type<uint>(rcp[i >> 3]);
            rec62[624u + id*16 + x] = as_type<uint>(value61);
          }
"""
def instrument(base):
    need(sha(base)==BASE,'original')
    s=base.decode()
    t=s[s.index('template <typename T>\nMETAL_FUNC void oscilla_q_resident('):]
    def patch(anchor,replacement,n):
        nonlocal t
        need(t.count(anchor)==n,anchor)
        t=t.replace(anchor,replacement)
    def after(anchor,suffix,n=2):
        patch(anchor,anchor+suffix,n)
    patch('oscilla_q_resident','oscilla_record62',2)
    patch('service_attention','witness62',1)
    patch('uint simd_group_id) {','uint simd_group_id, device uint* sink62) {',1)
    after('constant uint& length [[buffer(5)]],',' device uint* sink62 [[buffer(6)]],',1)
    patch('strides,tid,sg);','strides,tid,sg,sink62);',1)
    after('const int visible = min(kb_lim, min(kb_min_causal, NK_aligned));',INIT,1)
    after('const device T* V = denseV + kb * BK * 1024 + head * BV;',SLOT+HEADER)
    after('Stile.elems()[ii] *= float(scale2);\n    }',logits(16))
    patch('    // Do softmax',logits(48)+'    // Do softmax',2)
    patch('    Stile.template row_reduce<SumOp>(sum_score);',
          AFTER_SCALE+'    Stile.template row_reduce<SumOp>(sum_score);'+AFTER_SUM+logits(80)+scaled(112),2)
    after('native61[strip][i] = MulOp::apply(native61[strip][i], factor[i >> 3]);\n    }',scaled(240))
    after('else pv.run(left1, right, carry);',CARRY)
    after('O[(tm + y)*5120 + id*16 + x] = T(value61);',FINAL,1)
    return base+b'\n'+t.encode()

ORACLE='0b99cfe50f79dc2f2eaf25ee82ea5aedfe0a3acb21a812195f702c252767705e'
METAL='2fd9aeb528c9bab8771579a724c1a90884f87ae72d2b3f89ec86099f20dc2e33'
def fixture():
    data=source(HERE/'oracle.py',ORACLE)['fixture']()
    need(len(data)==N and sha(data)==INPUT,'stimulus')
    return data

def host():
    """Assemble the unchanged observer bindings directly from public fragments."""
    def part(name,pin):
        return pinned(HERE.parent/name,pin).decode()
    roles=part('RelayRoles/roles.mm','7aaee5bad404b2f0e4ead149544fc5ed62405cd52063c5090afda7dc8f436211')
    fixture_h=part('RelayRoles/fixture.hpp','56f4ae9702b089cdf0756540ef2be0440668466f2b011a9fd53530da067ecb84')
    socket=part('ReferenceControl/host.mm.in','db442c40031481d51bec4186e533e279ec6767fb0e6f1952ddea7d32c017d136')
    main=part('AttentionFragments/observer.mm.in','0d5607e163749c8932dd0f8f75fa4fb9053330b6a71067bcef608d99abb00dd8')
    def span(text,start,end):
        i=text.index(start)
        return text[i:text.index(end,i+len(start))]
    head=('#include <initializer_list>\n'+roles[:roles.index('#include "fixture.hpp"')]+
          span(fixture_h,'#include <bit>','namespace roles')+
          f'using U=uint32_t;\nconstexpr size_t guard=256, limit={PEAK};\n'+
          span(fixture_h,'inline void need(', 'inline H bf(')+
          span(roles,'#include <CommonCrypto/', 'using namespace roles;')+
          span(roles,'using Pipe=', '    void poison()')+
          span(roles,'    auto digest()', 'struct Bind')+
          span(roles,'static Pipe load(', 'static void dispatch(')+
          span(socket,'#include <charconv>','static int capture('))
    head=head.replace('typename T=H','typename T=uint8_t').replace('255','0xff')
    body=pinned(HERE/'capture.mm.in','4bf1e1746a761c06498f8c91b50fc54d0fc0d5f5ae56dc75638583f4bb870d03').decode()
    tail=main[main.index('int main('):].replace('"attention40"','"witness62"')
    return (head+body.replace('@PIN@',','.join(map(str,bytes.fromhex(INPUT))))+tail).encode()

HOST='ec71fc0edf68ce67d6ce959354daa241058ba7f22d84270c1c2406f4515e82ac'
def material():
    h=host()
    shader=instrument(plain())
    need(sha(h)==HOST and sha(shader)==METAL,'render drift')
    return h,shader
