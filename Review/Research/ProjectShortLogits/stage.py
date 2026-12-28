"""Audit the registered prompt shapes. Optionally stage a disposable, model-free Metal test."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parent / "project-interactive-check/Apps/BaselineBench"
NATIVE = "a21dc7fac2ce96e5e376af82a3367e11bbeb2167"
VERSIONS = {"mlx-swift":"7ede4fd6d05f63305c1c0ebf4f8c1909a637c574",
            "mlx-swift-lm":"f7184693987515412daf57f0fc2f4e2066a57524"}
RELEASE = {"Cmlx.o":"63821e676ec39f774978ad7b49bc06e818304e876d20546f830f5c338aa1e18d",
           "oscilla":"717fd8541c5a3796603cdd71f05c0baac86778bb9b5bf49734859a80ada122bc"}
SOURCES = (
    ("Package.resolved Sources/OscillaSessionKit/PromptReader.swift Sources/oscilla/Command.swift",
     "e2a32ca60298e67c05533e37441ca94b84845c2c015e03d26a17006e696879b0"),
    ("MLXLLM/Models/Qwen3.swift MLXLMCommon/KVCache.swift MLXLMCommon/AttentionUtils.swift "
     "MLXLLM/LLMModel.swift MLXLMCommon/PrefillParameters.swift MLXLMCommon/QuantizedVocabularyProjection.swift",
     "c8c0f674b25c4d2cd6bea2905a53842634a6aea6dfddf3c1b17be7e51930cbc4"),
    ("mlx-generated/steel_attention_nax.cpp mlx-generated/utils.cpp mlx/mlx/backend/common/metal_kernel.h "
     "mlx/mlx/backend/common/compiled.cpp mlx/mlx/utils.h mlx/mlx/fast.cpp mlx-generated/quantized_nax.cpp",
     "04c7dd6c488ecd8fa70d753a1467dc3222b9470f6c719d09c58f3dbef692cd42"),
    ("scaled_dot_product_attention.cpp device.cpp device.h quantized.cpp rope.cpp jit_kernels.cpp "
     "kernels.h utils.cpp utils.h","2a15a4a696ccf0f93a5c2267562079eb59baa467b49882ce0c7fccf21255ccc6"))
STREAM = "8a6d5da73ccd936020224997ccf15a89781ced1e136ea31ea21d03249e379686"
FOLLOW = "bc171b936aa272963da27876f07d26a537dc12a0dcf460465edd8f54d4b46a91"
SHADER = "b5a42464ae2b2442914e29dd5ff5b347f74fe11718d6108db18b3c36a662f0d3"
ENTRY = "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbfloat16"
ORDER = [0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0]
CASES = [(26,16414,17664),(42,42,1536)]
BUILD = b"""#!/bin/bash
set -eu
cd "$(dirname "$0")"
test "$OS_CORE_QUEUE" = 1 && test "$OS_LOCAL_M5_QUEUE" = 1 || exit 1
test ! -e bench && test ! -L bench || exit 1
umask 077
/usr/bin/clang++ -std=c++20 -O3 -fobjc-arc -fblocks -mmacosx-version-min=27.0 attention.mm -framework Foundation -framework Metal -o bench
"""


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def read(path,pin=None):
    check(not path.is_symlink() and path.is_file(), "missing input "+path.name)
    raw = path.read_bytes()
    check(pin is None or digest(raw)==pin, "changed input "+path.name)
    return raw


def shader(base):
    x = base/".build/xcode"
    checkout = x/"SourcePackages/checkouts"
    cm = checkout/"mlx-swift/Source/Cmlx"
    folders = [base,checkout/"mlx-swift-lm/Libraries",cm,cm/"mlx/mlx/backend/metal"]
    data = {}
    for folder,(names,pin) in zip(folders,SOURCES,strict=True):
        files = {k:read(folder/k) for k in names.split()}
        check(digest(encode({k:digest(v) for k,v in files.items()})) == pin,"source drift")
        data.update(files)
    versions = {p["identity"]:p["state"]["revision"] for p in json.loads(data["Package.resolved"])["pins"]}
    check(all(versions[k]==v for k,v in VERSIONS.items()),"implementation revision")
    parts = []
    for name in ("utils","steel_attention_nax"):
        f = data["mlx-generated/"+name+".cpp"]
        parts.append(f.split(b'R"preamble(',1)[1].split(b')preamble";',1)[0])
    for name,pin in RELEASE.items():
        binary = read(x/"Build/Products/Release"/name,pin)
        check(all(part in binary for part in parts), "missing JIT preamble")
    body = parts[1].split(b"void attention_nax(",1)[1].split(b"// Head-dim split attention kernel",1)[0]
    check(body.count(b"threadgroup_barrier(mem_flags::mem_none)")==2
          and b"threadgroup " not in body and b"return;" not in body.split(b"// Store results")[0]
          and b"metal::execution_simdgroup" in parts[1], "review lane ownership")
    fun = "attention_nax<bfloat16_t, 64, 32, 128, 128, 4, 1, bfloat16_t>"
    text = b"".join(parts) + f'\ntemplate [[host_name("{ENTRY}")]] [[kernel]] decltype({fun}) {fun};\n'.encode()
    check(digest(text)==SHADER,"changed expansion")
    return text


def schedule(n):
    if n<=2048:
        return [n]
    count = (n-1+2047)//2048
    width = (n-1+count-1)//count
    return [min(width,n-1-i) for i in range(0,n-1,width)]+[1]


def shape(q,k,pitch):
    check((q,k,pitch) in CASES,"not an isolated case")
    blocks, groups = (k+31)//32, (q+15)//16
    slots = 4*128*40*40*16*32*blocks
    return dict(q=q,k=k,pitch=pitch,offset=k-q,slabs=blocks,groups=groups,
                total_ops_with_padding=4*slots, empty_ops=(4-groups)*slots,
                valid_ops=4*128*40*40*(q*k-q*(q-1)//2), discarded_head_ops=2*(q-1)*5120*151936,
                active_append_bytes=q*163840)


def archive():
    docs = ROOT/"docs/prefill/project-cycle2"
    raw = read(docs/"aligned/data/processes.jsonl",STREAM)
    rows = list(map(json.loads,raw.splitlines()))
    check(rows[0]["executables"]["oscilla"]==RELEASE["oscilla"] and rows[0]["macos"]=="27.2"
          and rows[0]["cpu"]=="Apple M5 Pro", "aligned environment")
    verify = json.loads(read(docs/"evidence/follow16-01/verified.json",FOLLOW))
    check(rows[1]["case"]=="stream" and "result" not in rows[1], "stream control")
    launches = [(r["case"],r["result"]) for r in rows[2:-1] if r["arm"]=="oscilla"]
    check([k for k,_ in launches] == ["coding_prompt"]*5+["context_16k"]*5+["context_32k"]*5+
          ["follow_up","fresh_full"],"registered order")
    for k,t in launches:
        size,cap = {"coding_prompt":(42,1536),"context_16k":(16384,17664),
                    "context_32k":(32768,34048),"follow_up":(16384,17664),"fresh_full":(16414,17664)}[k]
        check([t["kv_bits"],t["prompt_tokens"],t["reused_tokens"],t["kv_allocated_bytes"]]
              == [16,size,0,cap*163840], "fresh geometry")
    w = launches[-2][1]["warm"]
    check([w["prompt_tokens"],w["reused_tokens"],w["kv_allocated_bytes"],w["kv_bits"]]
          == [16414,16388,17664*163840,16] and w["token_ids"]==[15221], "warm geometry")
    return dict(cases=[shape(*c) for c in CASES], original_visible_ms=w["first_text_s"]*1000,
                observed_visible_ms=[r["visible_ms"] for r in verify["observations"]],
                fallback={str(n):schedule(n) for n in (16384,32768,16414)})


def staged(base=BASE):
    source = shader(base)
    config = f'#define ENTRY @"{ENTRY}"\nconstexpr int order[]={{'+",".join(map(str,ORDER))+"};\n"
    files = {"stock.metal":source,"attention.mm":read(HERE/"attention.mm"),
             "config.h":config.encode(),"build.sh":BUILD}
    files["manifest.json"] = encode(dict(schema=1,native=NATIVE,versions=VERSIONS,release=RELEASE,
        inputs=[p for _,p in SOURCES],archives=[STREAM,FOLLOW],generator=digest(read(HERE/"stage.py")),
        files={name:digest(payload) for name,payload in files.items()}))
    return files


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    audit=archive()
    files=staged()
    if args.out:
        os.umask(0o077)
        d=args.out.absolute()
        check(d.parent==ROOT/".build" and d.resolve()==d,"use a direct private .build child")
        d.mkdir(mode=0o700)
        for name,blob in files.items():
            with (d/name).open("xb") as f:
                f.write(blob)
    print(encode(dict(audit,stage=digest(files["manifest.json"]),shader=SHADER)).decode())
