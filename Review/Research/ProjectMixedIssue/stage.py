"""CPU source assembly. Only the private stage contains the MLX helper."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/"scripts/first_read"
PINS={"project_hot_stage.py":"039779d64ce8d746cc48c3591125925ca38a9daa70796907d51b21da8f0d8b92",
      "project_hot.metal":"b03ffee758afb66f8ec96226f54a6a4ff88e1e215ee9546e4e44e965c1a3f443"}
PARENT="5807db036c17b01911eb156185bb3c09fb668949d6771aa531b557916d5945e4"
TRIALS="42f81032dd5bf0c02a4748e38061c09214ff152dec67caa94fcc354950c75ce8"
PRIOR=[
    ["1211d68a0768cd506cd171e326070c7833936a8a8e8d3a40b2a55b223bbd5138",
     "7de27a5cdff5e8d190da941ba54f498e2e99286e9ce47686b9208b73a94e3fbf"],
    ["46ff4e64e4fd177d590b455298b0eac6c4445600faf1c413a02789b269ebc47e",
     "92217545250ce169c838864b41c329d592d679509cef849248c8cad996dc5a29"]]
SHAPES=[[5120,17408],[17408,5120]]
MOTIFS=[[0,7,8],[7,8,9],[0,15,8],[0,8,16],[8,15,16],[15,16,24],[16,23,31]]
ROUNDS=[[0,1,2],[2,1,0],[1,2,0],[0,2,1],[2,0,1],[1,0,2]]
ORDER=[0,1,2]+sum(ROUNDS,[])
HEADERS={
    "MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h":"2f572492dbdd7328799522fb4dd00094f8d6c59537ed4b7a5734b6725303f1b0",
    "MetalPerformancePrimitives.framework/Headers/__impl/MPPTensorOpsMatMul2dImpl.h":"7b344600caeca7391f15b113654d77faf99832f445ac23cb764f28d92910bdbb",
    "Metal.framework/Headers/MTLCommandBuffer.h":"d84dda866f07ffc37ce68e3c635177373cdefa419fc1f64c766442ed81966895",
    "Metal.framework/Headers/MTLComputeCommandEncoder.h":"1ada0cf5aa9af0b3e4f635b6278d896a0ae5c0bfec615fbfd92c16984a1bb731",
    "metal_cooperative_tensor":"6741f8a5e601cd6d2d1ab9e9f25937f924765f9ffdcdbac54d964601e83e46a6",
    "metal_tensor":"f0e1bc0520109700013181f507da9355049c3068ec782f74c235ab508857e3c8",
    "metal_simdgroup_matrix":"b03b4b52518a4931a5637805d51be51f9a233b7e0dd90c580bd3ba7906648fd6"}
BUILD=b'''#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$OS_CORE_QUEUE" = 1 && test "$OS_LOCAL_M5_QUEUE" = 1 || exit 1
test ! -e bench && test ! -L bench || exit 1
xcrun clang++ -std=c++20 -O3 -fobjc-arc -fblocks -mmacosx-version-min=26.0 host.mm \\
    -framework Foundation -framework Metal -o bench
'''


def require(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def enc(obj):
    return (json.dumps(obj,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode()


def read(path,pin=None):
    require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<8<<20,"invalid "+path.name)
    b=path.read_bytes()
    require(pin is None or digest(b)==pin,"changed "+path.name)
    return b


def sdk():
    root=Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks")
    kit,=Path("/var/run/com.apple.security.cryptexd/mnt").glob(
        "com.apple.MobileAsset.MetalToolchain-v27.2.47.0.*/Metal.xctoolchain/usr/metal/32023/lib/clang/32023/include/metal")
    for name,pin in HEADERS.items():
        read((kit if name.startswith("metal_") else root)/name,pin)


def prior():
    raw=read(HERE.parents[1]/"docs/prefill/project-cycle/evidence/hot-01/records/trials.jsonl",TRIALS)
    records=[json.loads(v) for v in raw.splitlines()[:2]]
    require(all(r["source"]==PARENT for r in records) and
            [[r["dyadic"],r["mixed"]] for r in records]==PRIOR,"prior control")


def fixture(kind,left):
    # All defined values are exact BF16. Negative zero is deliberately retained.
    raw=bytearray()
    for i in range(8*(16 if left else 64)*32):
        x=((i+1)*747796405+(13 if left else 971))&0xffffffff
        x=((x^(x>>16))*2246822519)&0xffffffff
        x^=x>>13
        row,pos=divmod(i,32)
        seed=row//(16 if left else 64)
        bits=(x&0x807f0000)|((116+x%15)<<23)
        if kind==1 or (kind==0 and seed<7):
            if kind==1:
                v=(x%15-7)/8
            elif left:
                v=dict(zip(MOTIFS[seed],(4096.,(1+row%4)/8192.,-4096.))).get(pos,0.)
                if row&4:
                    v=-v
            else:
                v=(-1 if row&1 else 1)*(1+(row%7)/128)
            bits=struct.unpack("<I",struct.pack("<f",v))[0]
        require(bits&65535==0,"inexact fixture")
        raw.extend(struct.pack("<H",bits>>16))
    return bytes(raw)


def shader(source):
    for name,pin in PINS.items():
        read(SRC/name,pin)
    hot=runpy.run_path(str(SRC/"project_hot_stage.py"))
    raw=hot["metal"](hot["helper"](source))
    require(digest(raw)==PARENT,"wrong installed helper")
    head,body=raw.decode().split("kernel void proj_helper(",1)
    # Supply the same BF16 words directly to both operations. Retain all
    # register unpacking and the two ordered 16x32 helper calls.
    base="kernel void proj_helper("+body.split("kernel void proj_persistent(",1)[0]
    require(base.count("const device float*")==2 and base.count("HotFrag::mma(")==2,"NAX body")
    base=base.replace("const device float*","const device bfloat*")
    loop,store=base.split("\n    }\n  }\n\n  STEEL_PRAGMA_UNROLL\n  for (short i=0; i<8; ++i) {")
    store="  STEEL_PRAGMA_UNROLL\n  for (short i=0; i<8; ++i) {"+store.rstrip()[:-1]
    slot="((2u*t+uint(s))*8u+tile)"
    require(store.count("tile*16u")==1,"trace index")
    trace=loop.replace("proj_helper(","proj_helper_trace(")+"\n"+store.replace("tile*16u",slot+"*16u")+"\n    }\n  }\n}\n"
    template,tail=read(HERE/"classic.metal").decode().split("// @STORE\n")
    final,cast=tail.split("// @CAST\n")
    def classic(audit):
        return (template.replace("@SUFFIX","_trace" if audit else "")
                .replace("// @CHECK",final.replace("@TILE",slot) if audit else "")
                .replace("// @FINAL","" if audit else final.replace("@TILE","tile")))
    src="\n".join((head,base,trace,classic(False),classic(True),cast))
    require("@" not in src and src.count("kernel void ")==5 and src.count(slot)==2
            and src.count("simdgroup_multiply_accumulate(")==2,"kernel assembly")
    return src.encode()


def header():
    def values(a):
        return json.dumps(a).replace("[","{").replace("]","}")
    return (f"constexpr unsigned shapes[][2]={values(SHAPES)};\n"
            f"constexpr unsigned motifs[][3]={values(MOTIFS)};\n"
            f"constexpr unsigned order[]={values(ORDER)};\n"
            f"constexpr const char* prior[][2]={values(PRIOR)};\n").encode()


def manifest(shader_hash):
    return enc(dict(schema=1,parent=PARENT,archive=TRIALS,parents=PINS,headers=HEADERS,
        local={k:digest(read(HERE/k)) for k in ("stage.py","probe.py","classic.metal","host.mm")},
        staged={"plan.h":digest(header()),"mixed.metal":shader_hash,"host.mm":digest(read(HERE/"host.mm")),
                "build.sh":digest(BUILD)}))


def stage(folder,source,shader_hash):
    prior()
    sdk()
    raw=shader(source)
    require(digest(raw)==shader_hash,"wrong assembled shader")
    data=manifest(shader_hash)
    folder.mkdir(mode=0o700)
    for name,b in {"build.sh":BUILD,"host.mm":read(HERE/"host.mm"),"plan.h":header(),
                   "mixed.metal":raw,"manifest.json":data}.items():
        with (folder/name).open("xb") as f:
            f.write(b)
    return digest(data)
