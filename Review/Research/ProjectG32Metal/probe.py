"""Independent scalar fixtures and disposable native group-32 probe.

    python3 -I -B -S probe.py stage DEST [--root F00D709]
    bash DEST/build.sh
    DEST/check > DEST/result.json
    python3 -I -B -S probe.py verify DEST/result.json

The coordinator holds the hardware lock for build and check. No weighting,
model data or project reader enters this synthetic diagnostic.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import struct


HERE = Path(__file__).resolve().parent
STAGE = "8c249f43a33f157e0138fcfec505309873f591947d86e5f0355267a3d9f5fe64"
if sha256((HERE/"stage.py").read_bytes()).hexdigest()!=STAGE:
    raise ValueError("Changed group-32 source pins")
g32 = runpy.run_path(str(HERE/"stage.py"))
MLX = "7ede4fd6d05f63305c1c0ebf4f8c1909a637c574"
QUANTIZED = "18f40e4b6d2d16e36e7a422a663451c68afed4417ce22436f120ad079ba59595"
CAPACITY = 33792
ROWS = list(range(33))+[511,512,2043,2044,30659,30660,32703,32704,32766,CAPACITY-1]
HEADS = 8
BUILD = r'''#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$OS_CORE_QUEUE" = 1 && test "$OS_LOCAL_M5_QUEUE" = 1 || exit 1
test ! -e check && test ! -L check || exit 1
xcrun clang++ -std=c++20 -fblocks -fobjc-arc -O2 -mmacosx-version-min=26.0 \
    probe.mm -framework Foundation -framework Metal -o check
'''


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def fpbits(value):
    return struct.unpack("<I",struct.pack("<f",value))[0]


def widen(word):
    return struct.unpack("<f",struct.pack("<I",word << 16))[0]


def f32(value):
    return struct.unpack("<f",struct.pack("<f",value))[0]


def bf(value):
    bits = fpbits(value)
    return (bits + 0x7fff + ((bits >> 16)&1)) >> 16


def nearest(value):
    return int(math.copysign(math.floor(abs(value)+0.5),value))


def fixture(which):
    # Alternating endpoints, single-sign groups, three constants and
    # a non-BF16 scale. No halfway decisions in the 4-bit codes.
    values = []
    for i in range(32):
        j = (7*i+3*which+5*(i//16))%16
        sample = (j-8,j-7,j+1,j%15-15,3,-5,0,j%14-10)[which%8]
        values.append(bf(sample*2.0**(which//8-2)))
    return values


def oracle(words):
    """Scalar field-by-field packing, independent of SIMD and cache pitches."""
    x = [widen(w) for w in words]
    low, high = min(x), max(0.,max(x))
    edge = low if abs(low)>abs(high) else high
    step = max(f32(f32(high-low)/15.),f32(1e-7))
    if abs(low)<=abs(high):
        step = -step
    zero = nearest(f32(edge/step))
    delta, origin = (f32(edge/zero),edge) if zero else (step,0.)
    levels = [min(15,max(0,nearest(f32(f32(t-origin)/delta)))) for t in x]
    scale, bias = bf(delta),bf(origin)
    # Codes use the full delta. The decoder consumes rounded fields.
    packed = [sum(levels[i+k] << (4*k) for k in range(8)) for i in range(0,32,8)]
    dense = [fpbits(f32(code*widen(scale))+widen(bias)) for code in levels]
    return packed,scale,bias,dense


def release_fields(words):
    # Separate scalar reading of mlx-swift 7ede4fd6's affine_quantize
    # specialization. Its upper endpoint starts at zero. Even lanes
    # incorporate the next channel and write one byte for each pair.
    x = [widen(w) for w in words]
    lo,hi = math.inf,0.
    for item in x:
        lo,hi = min(lo,item),max(hi,item)
    s = max(f32(f32(hi-lo)/15.),f32(1.e-7))
    lower = abs(lo)>abs(hi)
    if not lower:
        s = -s
    edge = lo if lower else hi
    z = nearest(f32(edge/s))
    bias = edge if z else 0.
    if z:
        s = f32(edge/z)
    q = [min(15,nearest(f32(f32(t-bias)/s))) for t in x]
    pairs = bytes(q[i] | (q[i+1]<<4) for i in range(0,len(q),2))
    return list(struct.unpack("<4I",pairs)),bf(s),bf(bias)


def policy_delta():
    # Compare source expressions for packed fields, without executing MLX.
    categories = []
    counts = [0]*3
    for i in range(32):
        native = oracle(fixture(i))[:3]
        other = release_fields(fixture(i))
        if other!=native:
            categories.append(i)
        for j,(a,b) in enumerate(zip(native,other)):
            counts[j] += sum(x!=y for x,y in zip(a,b)) if isinstance(a,list) else int(a!=b)
    return dict(mlx_swift=MLX,quantized_cpp_sha256=QUANTIZED,templates=32,changed=categories,
                packed_word_diffs=counts[0],scale_diffs=counts[1],bias_diffs=counts[2])


def table():
    def literal(seq):
        return "{"+",".join(str(x)+"u" for x in seq)+"}"
    lines = ["#pragma once", "static constexpr unsigned capacity = "+str(CAPACITY)+";",
             "static constexpr unsigned positions[] = "+literal(ROWS)+";",
             "struct Sample { uint16_t input[32]; uint32_t codes[4]; uint16_t scale, bias; uint32_t decoded[32]; };",
             "static constexpr Sample samples[] = {"]
    for i in range(32):
        values = fixture(i)
        codes,scale,bias,decoded = oracle(values)
        lines.append("    {"+",".join((literal(values),literal(codes),str(scale),str(bias),literal(decoded)))+"},")
    return ("\n".join(lines)+"\n};\n").encode()


def expected(identity):
    tested = len(ROWS)*HEADS
    return dict(schema=1,source=identity,device="Apple M5 Pro",bits=4,group_size=32,
                capacity=CAPACITY,positions=ROWS,cache_bytes=CAPACITY*HEADS*160,
                appended_groups=tested*8,packed_code_bytes=tested*128,metadata_bytes=tested*32,
                inactive_cache_bytes=(CAPACITY-len(ROWS))*HEADS*160,guard_bytes=17*512,
                unpacked_words=tested*256,queries=2,gqa_heads=40,blocks=32,attention_length=33,
                compared_partial_bytes=2*40*32*(256+8),scalar_partial_words=40*32*130,
                changed_input_bytes=0,changed_guard_bytes=0,changed_inactive_bytes=0,
                code_byte_mismatches=0,metadata_byte_mismatches=0,unpack_mismatches=0,
                gqa_byte_mismatches=0,zero_query_mismatches=0,nonfinite_count=0,nonzero_exercised=True)


def generated(root):
    raw = {k:(root/k).read_bytes() for k in g32["PINS"]}
    kernel = g32["transform"](raw)[g32["KERNEL"]]
    host = (HERE/"probe.mm").read_bytes()
    files = {"LongContext.hpp":kernel,"expected.hpp":table(),"build.sh":BUILD.encode(),"probe.mm":host}
    manifest = dict(version=1,base=g32["REVISION"],transform=STAGE,program=digest(Path(__file__).read_bytes()),
                    inputs=g32["PINS"],outputs=g32["OUTPUTS"],files={k:digest(v) for k,v in files.items()})
    files["manifest.json"] = encode(manifest)
    identity = digest(files["manifest.json"])
    files["identity.hpp"] = ('#define G32_IDENTITY "'+identity+'"\n').encode()
    return files,identity


def stage(root,dest):
    files,identity = generated(root)
    dest.mkdir(mode=0o700)
    for name,data in files.items():
        with (dest/name).open("xb") as stream:
            stream.write(data)
    return identity


def verify(raw,identity):
    def unique(pairs):
        data = dict(pairs)
        if len(data)!=len(pairs):
            raise ValueError("Duplicate field")
        return data
    actual = json.loads(raw,object_pairs_hook=unique)
    if encode(actual)!=encode(expected(identity)):
        raise ValueError("Unexpected group-32 probe identity, coverage, guards or result")
    return dict(checked=actual,probe_sha256=digest(raw),source_policy_comparison=policy_delta(),
                scope="Synthetic native append, unpack and first pass only. MLX comparison is scalar source analysis.")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("stage","verify"))
    p.add_argument("path",type=Path)
    p.add_argument("--root",type=Path,default=HERE.parents[1])
    args = p.parse_args()
    if args.mode=="stage":
        print(stage(args.root,args.path))
    else:
        print(encode(verify(args.path.read_bytes(),generated(args.root)[1])).decode(),end="")
