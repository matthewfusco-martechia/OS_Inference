"""Offline renderer only. No build, device, CLI or admission."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = 'f0f75db26212d9566b5fb76a4e733b38a0a054f6c4700445f19b28d09cdd9712'
METAL = 'f50d40af7b8fbf60bdd868e3e07e85b4c0aaeee7423b9a3ad2493362b732cf1a'
SIZE = 299520

def checked(p, digest):
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=digest:
        raise ValueError(p.name)
    return runpy.run_path(str(p))

def fixture():
    return (b'layout53/v1 m16n32k16 pv.nn.f32.bf16.f32.relaxed pv.nn.f32.bf16.f32.strict '
            b'qk.nt.bf16.bf16.f32.relaxed abc lanes32 slots64 le.u32x4 bytes299520 shader.sha256='
            +METAL.encode('ascii')+b'\n')

def _render(base):
    if sha256(base).hexdigest()!=BASE:
        raise ValueError('host baseline')
    s=base.decode()
    def section(a,b):
        return s[s.index(a):s.index(b,s.index(a)+len(a))]
    # Keep proven socket, device, allocation, pipeline, command lifecycle and main.
    head=(s[:s.index('namespace roles')] +
          'using U=uint32_t;\nconstexpr size_t guard=256, limit=300032;\n' +
          section('inline void need(', 'inline H bf(') +
          section('#include <CommonCrypto/', 'using namespace roles;') +
          section('using Pipe=', '    void poison()') +
          section('    auto digest()', 'struct Bind') +
          section('static Pipe load(', 'static void dispatch('))
    head=(head.replace('typename T=H','typename T=uint8_t')
              .replace('memset(b.contents,255,','memset(b.contents,0xa5,')
              .replace('==255','==0xa5'))
    request=fixture()
    start=(section('#include <charconv>', '    static_assert(M==') +
           section('    static_assert(std::endian', '    constexpr U Q=') +
           f'    constexpr U total={len(request)}, payload=3*3*32*65*16;\n' +
           '    static_assert(payload==299520 && payload+2*guard==limit);\n' +
           section('    std::vector<uint8_t> raw', '    constexpr std::array<uint8_t,32> pin=') +
           '    constexpr std::array<uint8_t,32> pin={'+','.join(map(str,sha256(request).digest()))+'};\n' +
           section('    auto verifyInput=', '    Buf q(d,Q)'))
    start=start.replace('attention40.metallib','layout53.metallib').replace('@"check_attention40",128','@"layout53",32')
    body="""    Buf out(d,payload);
    auto verify=[&](){
        verifyInput();
        need(out.n==payload && out.b.length==limit && live==limit && peak==live,"buffers");
        need(out.b.gpuAddress && (out.b.gpuAddress+guard)%guard==0 &&
             reinterpret_cast<uintptr_t>(out.data())%guard==0,"alignment");
        out.verify();
    };
    verify();
    for (size_t i=0;i<out.n;++i) need(out.data()[i]==0xa5,"initial poison");
    @autoreleasepool {
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        need(cmd && enc,"command");
        [enc setComputePipelineState:pipe];
        [enc setBuffer:out.b offset:guard atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(3,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        need(cmd.status==MTLCommandBufferStatusCompleted && !cmd.error,"GPU error");
    }
    verify();
    const auto hash=out.digest();
    need(fwrite(out.data(),1,out.n,stdout)==out.n && !fflush(stdout) && !ferror(stdout),"output");
    barrier(fd,'D','E');
    verify();
    need(hash==out.digest(),"output drift");
    return 0;
}
"""
    return (head+start+body+s[s.index('int main('):].replace('"attention40"','"layout53"')).encode()

def material():
    api=checked(HERE.parents[1]/'Research/AttentionFragments/attention40.py',
                'bf992b3d10e8339e2fac076700c67f5b7a13d0f2a75d6255e5af1119dcda815e')
    layout=checked(HERE/'layout.py','ff62d302c0906ca42702564f02bb300ad6a7bd1812ffe93bf0af29f238d8df48')
    src=_render(api['material']()[0])
    if sha256(src).hexdigest()!=HOST or sha256(fixture()).hexdigest()!=INPUT:
        raise ValueError("host ABI")
    shader=layout['emit']().encode()
    if layout['SIZE']!=SIZE or sha256(shader).hexdigest()!=METAL:
        raise ValueError('layout ABI')
    return src,shader

HOST='e7b2e5e639e5d86c9699ff0c9ca4b0fbfbc8b6dfa7a0b50a132fb2fefba63adb'
INPUT='02f55c58a1aa134dbe048006dcdd347a1eea792d6fc7a50d57ca0b6eb768385b'
