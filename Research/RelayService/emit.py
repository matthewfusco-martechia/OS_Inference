"""Offline standalone entry points. Never publish generated Metal."""
from hashlib import sha256
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]/"Review"
PACKED="af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b"
RESIDENT="7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040"
PRE="""#include <metal_stdlib>
using namespace metal;
template<typename T> struct Limits;
template<> struct Limits<float> { static constant constexpr float finite_min=-0x1.fffffep127f; };
using bfloat16_t=bfloat;
"""
def body(path,pin,key):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError(key)
    return PRE+raw.decode().split('static let '+key+' = ###"""')[1].split('"""###')[0]

def packed(path,local):
    src=body(path,PACKED,"vector" if local else "header")
    src=src[:src.index("\n}",src.index("METAL_FUNC void qmm_t_nax_staged_impl("))+2]
    unused="template <typename T>\nMETAL_FUNC void adjust_matrix_offsets("
    if src.count(unused)!=2:
        raise ValueError("batch routines")
    for _ in range(2):
        pos=src.index(unused)
        src=src[:pos]+src[src.index("\n}",pos)+2:]
    return src+"""
kernel void @NAME(const device bfloat* x [[buffer(0)]],const device uint* codes [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],const device bfloat* biases [[buffer(3)]],
    device bfloat* output [[buffer(4)]],constant int* shape [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat rhs[2*64*72];
    @SWIZZLE
    qmm_t_nax_staged_impl<bfloat,64,4,bfloat,64,64,64,16>(
        codes,scales,biases,x,output,rhs,shape[2],shape[1],shape[0],shape[2],tid,sg,lane);
}
""".replace("@NAME","service_local" if local else "service_plain").replace("@SWIZZLE","""
    const uint ix=tid.x+uint(shape[1]/64)*(tid.y&3u);
    tid=uint3(ix/4u,(tid.y&~3u)+(ix&3u),0);""" if local else "")

def attention():
    return body(ROOT/"Research/RegisteredSources/M5AttentionNextSource.swift",RESIDENT,"resident")+"""
kernel void service_attention(const device bfloat* q [[buffer(0)]], const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]], device bfloat* context [[buffer(3)]],
    constant int64_t* strides [[buffer(4)]],constant uint& length [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]]) {
    oscilla_q_resident<bfloat>(q,k,v,context,2048,length,0.08838834764831845f,strides,tid,sg);
}
"""

DIGEST={"staged":"d403dcfc14e077655443a7bfba1f0cfb35c66f1aa8325340aed3fa95816f820f",
        "local":"66bcac7d91fb07690ebf9de62bc8e605ebb47e6cfb3c756fe68f04bad5c352b7",
        "attention":"eb5e9bb8c5188de6ed7c5349543572963e07c9ab97d37ffffdc2571a2be661f3"}

if __name__=="__main__":
    p,out=map(Path,sys.argv[1:])
    for k,src in (("staged",packed(p,False)),("local",packed(p,True)),("attention",attention())):
        if sha256(src.encode()).hexdigest()!=DIGEST[k]:
            raise ValueError(k)
        with (out/(k+".metal")).open("x") as f:
            f.write(src)
        print(k,sha256(src.encode()).hexdigest())
