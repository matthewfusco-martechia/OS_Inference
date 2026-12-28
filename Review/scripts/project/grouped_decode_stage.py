"""Source-only stage for an isolated Qwen3-14B affine4 decode-attention screen.

python3 -I -B -S scripts/project/grouped_decode_stage.py NEW_DIR [--engine ROOT]
The engine root must contain the pinned project-session adapter sources.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from textwrap import dedent,indent


HERE = Path(__file__).resolve().parent
PINS = {
    "OscillaEngine/Metal/ProjectAttention.hpp":"851df1facb2bb055c9e5e81a77a36446a63e67850c100e2e9288cb600378395f",
    "OscillaEngine/Metal/MetalBackend.mm":"ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
    "OscillaEngine/Metal/LongContext.hpp":"7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
    "OscillaKernels/Metal/Attention.metal.swift":"56f53d0fb929f1ae1baf9907d0cd883ce99ddac33b951232697eebe5b59182d0",
    "OscillaKernels/Metal/Prelude.metal.swift":"d5bf1f7d52d478870eaea452708bbe62e7c6edf0a3f0d6fb5afdf5d453095e95",
}
ORDER = [0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0]
BUILD = '''#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e bench && test ! -L bench || exit 1
xcrun clang++ -std=c++20 -fblocks -fobjc-arc -O3 -mmacosx-version-min=26.0 \\
    host.mm -framework Foundation -framework Metal -o bench
'''


def check(test,reason):
    if not test:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def fixtures():
    entries = []
    for prompt,cap in ((8192,6144),(32704,30660)):
        for count in (1,2,4,8):
            for scenario in ("equal","staggered","unrelated"):
                stagger = [9,63,2,35,1,44,17,55][:count]
                steps = [1]*count if scenario=="equal" else stagger
                prefix = 0 if scenario=="unrelated" else cap
                lengths = [prompt+step for step in steps]
                # Reserve the usual 64 generated IDs. The first prediction
                # comes from prompt logits. Step j appends generated token j.
                entries.append(dict(name=f"{prompt}-{count}-{scenario}",prompt=prompt,sessions=count,
                                    scenario=scenario,prefix=prefix,pitch=(prefix+511)//512*512,
                                    capacity=(prompt+64-prefix+511)//512*512,lengths=lengths,
                                    seed=24791+193*len(entries)))
    return entries


def parameters():
    return dict(cases=fixtures(),order=ORDER,methods=["separate","grouped_or_fallback"],
                shape=dict(layers=1,kv_heads=8,heads=40,head_dimension=128,group_size=64,cache_bits=4),
                language="3.1",math="relaxed",accumulator="fp32",partials="bf16",output="bf16")


def read(root):
    result = {}
    for path,pin in PINS.items():
        raw = (root/"Sources"/path).read_bytes()
        check(digest(raw)==pin,"changed engine input "+path)
        result[Path(path).name] = raw.decode()
    return result


def config(backend):
    start = backend.index("unsigned attentionBlocks(")
    lines = [backend[start:backend.index("\n}",start)+2],"static constexpr Trial trials[] = {"]
    for entry in fixtures():
        args = [entry[k] for k in ("prompt","sessions","prefix","pitch","capacity","seed")]
        lines.append('    {"'+entry["name"]+'",'+",".join(map(str,args))+
                     ",{"+",".join(map(str,entry["lengths"]))+"}},")
    lines.extend(["};","static constexpr unsigned order[] = {"+",".join(map(str,ORDER))+"};"])
    return ("\n".join(lines)+"\n").encode()


def change(s,old,new):
    check(s.count(old)==1,"ambiguous source anchor "+old)
    return s.replace(old,new)


def shaders(src):
    def swift(name):
        text = src[name+".metal.swift"]
        return dedent(text.split('#"""',1)[1].split('"""#',1)[0])
    def cpp(name):
        return src[name+".hpp"].split('R"metal(',1)[1].split(')metal"',1)[0]
    long,project = cpp("LongContext"),cpp("ProjectAttention")
    # The stock contiguous first pass and the complete second pass are the
    # one-session oracle. This split-storage control changes only indexing
    # and batches independent dispatches in grid.y.
    name = "osc_project_attention4_gqa5"
    base = project[project.index("kernel void "+name):].rstrip()
    base = change(base,"constant uint& length","constant uint* lengths")
    base = change(base,"const uint head = group.x * 5;",
                  "const uint length = lengths[session];\n    const uint head = (session * 8 + group.x) * 5;")
    separate = change(base,name,"probe_separate")
    separate = change(separate,"const uint block = group.z;",
                      "const uint session = group.y;\n    const uint block = group.z;")
    separate = change(separate,"group.x * capacity + (t - prefix)",
                      "(session * 8 + group.x) * capacity + (t - prefix)")
    start = base.index("    for (uint t = block;")
    body = base.index("        #pragma clang loop",start)
    end = base.index("\n    }\n",body)
    update = dedent(base[body:end])
    check(base[body:end] in long[long.index("kernel void osc_cache_attention4_gqa5"):],
          "different arithmetic")
    template = (HERE/"grouped_decode.metal").read_text().rstrip()
    check(template.count("// @SOFTMAX")==2,"unexpected update count")
    for width in (12,8):
        template = change(template,"\n"+" "*width+"// @SOFTMAX","\n"+indent(update," "*width))
    group = change(base,"uint lane [[thread_index_in_simdgroup]])",
                   "uint session [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])")
    group = change(group,base[start:end+6],template)
    parts = [swift("Prelude"),swift("Attention"),long,separate]
    for n in (2,4,8):
        parts.append(change(group,name,"probe_group"+str(n)).replace("@S",str(n)))
    source = "\n".join(parts)+"\n"
    check(source.count("simd_sum(dot(q[i], key))")==8 and "@SOFTMAX" not in source,
          "unexpanded arithmetic")
    return source.encode()


def manifest(files):
    check(set(files)=={"build.sh","cases.h","host.mm","decode.metal"},"stage files")
    return dict(schema=1,parents=PINS,parameters=parameters(),
                generators={name:digest((HERE/name).read_bytes()) for name in
                            ("grouped_decode_stage.py","grouped_decode.mm","grouped_decode.metal")},
                staged={name:digest(data) for name,data in files.items()})


def stage(output,engine):
    src = read(engine)
    files = {"build.sh":BUILD.encode(),"cases.h":config(src["MetalBackend.mm"]),
             "host.mm":(HERE/"grouped_decode.mm").read_bytes(),"decode.metal":shaders(src)}
    data = encode(manifest(files))
    output.mkdir(mode=0o700,parents=True)
    for name,value in files.items():
        (output/name).write_bytes(value)
    (output/"manifest.json").write_bytes(data)
    return digest(data)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--engine",type=Path,default=HERE.parents[1])
    args = p.parse_args()
    print(stage(args.directory,args.engine))
