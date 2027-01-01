"""Offline source emitter and raw layout auditor. No compiler or launcher."""
from hashlib import sha256
from pathlib import Path
from struct import Struct

HERE = Path(__file__).resolve().parent
CASES = ('pv_relaxed','pv_strict','qk_relaxed')
LIMIT = 64
REC = Struct('<4I')
EMPTY = 0xffffffff
SIZE = 3*3*32*(LIMIT+1)*REC.size

def require(ok, message):
    if not ok:
        raise ValueError(message)

def checked(path, digest, *symbols):
    b = path.read_bytes()
    require(sha256(b).hexdigest() == digest and all(s.encode() in b for s in symbols),path.name)
    return b.decode()

def audit():
    checked(HERE.parents[1]/'Review/Research/RegisteredSources/M5AttentionNextSource.swift',
            '7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040',
            'ct_b[kElemsPerFrag + i] = Bn1[i]', 'Ktile.frag_at(1, 0)', 'Vtile.frag_at(0, 1)')

def emit():
    audit()
    return """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template <typename T>
inline void describe53(thread T& t, device uint4* out, uint tag, uint lane) {
    const uint n = uint(t.get_capacity());
    device uint4* p = out + (tag * 32u + lane) * 65u;
    p[0] = uint4(tag, lane, uint(t.get_rank()), n);
    for (uint i=0u; i<64u; ++i) {
        uint4 rec = uint4(i, 2u, 0xffffffffu, 0xffffffffu);
        if (i < n) {
            const short index = short(i);
            if (t.is_valid_element(index)) {
                const auto xy = t.get_multidimensional_index(index);
                rec = uint4(i, 1u, uint(xy[0]), uint(xy[1]));
            } else {
                rec.y = 0u;
            }
        }
        p[1u+i] = rec;
    }
}

template <typename A, bool transposeB, bool relaxed>
inline void operands53(device uint4* out, uint base, uint lane) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, transposeB, relaxed,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<A,bfloat,float>();
    auto b = op.template get_right_input_cooperative_tensor<A,bfloat,float>();
    auto c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>,
        metal::remove_addrspace_t<decltype(b)>, float>();
    describe53(a, out, base, lane);
    describe53(b, out, base+1u, lane);
    describe53(c, out, base+2u, lane);
}

kernel void layout53(device uint4* out [[buffer(0)]],
                     uint3 g [[threadgroup_position_in_grid]],
                     uint3 grid [[threadgroups_per_grid]],
                     uint3 size [[threads_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint width [[threads_per_simdgroup]]) {
    if (any(grid != uint3(3,1,1)) || any(size != uint3(32,1,1)) || width != 32u) return;
    if (g.x == 0u) operands53<float,false,true>(out, 0u, lane);
    if (g.x == 1u) operands53<float,false,false>(out, 3u, lane);
    if (g.x == 2u) operands53<bfloat,true,true>(out, 6u, lane);
}
"""

def shape(tag):
    return (16,16) if tag%3==0 else (16,32) if tag==7 else (32,16)

def legacy(tag,lane,i):
    # Stored fragment x,y prior to any NT transpose. Extra slots had no assignment.
    if i >= (8 if tag%3==0 else 16):
        return None
    x = ((lane>>3)&1)*8 + (lane&1)*4 + i%4
    y = ((lane>>4)&1)*4 + ((lane>>1)&3) + ((i>>2)&1)*8
    return x+(16 if i>=8 and tag!=7 else 0), y+(16 if i>=8 and tag==7 else 0)

def inspect(data):
    require(type(data) is bytes and len(data)==SIZE,'length')
    it = REC.iter_unpack(data)
    report = {}
    maps = []
    for tag in range(9):
        w,h = shape(tag)
        seen, slots, caps, errors = set(), {}, [], []
        duplicates = outside = invalid = 0
        for lane in range(32):
            t,l,rank,n = next(it)
            require((t,l,rank)==(tag,lane,2) and n<=LIMIT,'header or truncation')
            caps.append(n)
            for i in range(LIMIT):
                j,state,x,y = next(it)
                require(i==j and (state in (0,1) if i<n else state==2),'slot')
                if state!=1:
                    require((x,y)==(EMPTY,EMPTY),'unused coordinates')
                    invalid += state==0
                    actual = None
                else:
                    actual = x,y
                    slots[lane,i] = actual
                    if x>=w or y>=h:
                        outside += 1
                    elif actual in seen:
                        duplicates += 1
                    else:
                        seen.add(actual)
                expected = legacy(tag,lane,i)
                if actual!=expected:
                    errors.append((lane,i,expected,actual))
        maps.append(slots)
        missing = w*h-len(seen)
        report[CASES[tag//3]+'.'+'ABC'[tag%3]] = dict(
            shape=shape(tag), capacity_range=(min(caps),max(caps)), valid=len(slots), invalid=invalid,
            missing=missing, duplicates=duplicates, outside=outside, bijective=not (missing or duplicates or outside),
            fixed_slot_differences=len(errors), first=errors[0] if errors else None)
    delta = {k:sum(a.get(i)!=b.get(i) for i in a.keys()|b.keys())
             for k,a,b in zip('ABC',maps[:3],maps[3:6])}
    return dict(planes=report,pv_valid_slot_changes=delta,
                complete=all(r['bijective'] for r in report.values()),
                fixed_compatible=all(r['bijective'] and not r['fixed_slot_differences'] for r in report.values()))
