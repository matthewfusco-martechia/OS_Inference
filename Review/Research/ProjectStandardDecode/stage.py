"""Recreate the standard BF16 decode kernels from a21dc7f. Never patch the checkout."""
from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BACKEND = "Sources/OscillaEngine/Metal/MetalBackend.mm"
LONG = "Sources/OscillaEngine/Metal/LongContext.hpp"
KERNEL = "Sources/OscillaKernels"
SOURCES = "6cd3a67f27f2f031792d304fcae6fd08dddeb6866da06632ee5228ae644948f7"
NAME = "osc_merge_4planes"
ORDER = [0,1,1,0, 1,0,0,1, 1,0,0,1, 0,1,1,0]
BUILD = """#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e bench && test ! -L bench || exit 1
xcrun clang++ -std=c++20 -O3 -fobjc-arc -fblocks -mmacosx-version-min=26.0 probe.mm \\
    -framework Foundation -framework Metal -o bench
"""


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def one(s, old, new):
    check(s.count(old) == 1, "changed anchor " + old[:40])
    return s.replace(old, new)


def read(root):
    paths = [BACKEND, LONG, KERNEL+"/MetalContext.swift", "Sources/OscillaEngine/Engine.cpp",
             "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift",
             "Apps/BaselineBench/Sources/oscilla/Command.swift"]
    paths += [str(p.relative_to(root)) for p in (root/KERNEL/"Metal").glob("*.metal.swift")]
    check(all(not (root/p).is_symlink() for p in paths), "symlinked source")
    files = {p:(root/p).read_bytes() for p in paths}
    check(digest(encode({p:digest(v) for p,v in files.items()})) == SOURCES, "stock tree drift")
    return {p:v.decode() for p,v in files.items()}


def extract(files):
    # Mirror KernelSource.all, including Swift raw multiline indentation and joining.
    families = {}
    for path, text in files.items():
        if path.endswith(".metal.swift"):
            key, raw = re.search(r'static let (\w+) = #"""\n(.*?)\n    """#', text, re.S).groups()
            check(all(not line or line.startswith("    ") for line in raw.splitlines()), "Swift literal")
            families[key] = "\n".join(line[4:] for line in raw.split("\n"))
    order = re.search(r'\[([\w, ]+)\]\.joined', files[KERNEL+"/MetalContext.swift"])[1].split(", ")
    check(len(order) == 12 and set(order) == families.keys(), "missing library")
    stock = "\n".join(families[k] for k in order) + files[LONG].split('R"metal(',1)[1].split(')metal"',1)[0]
    return stock, families["prelude"], families["attention"]


def candidate(prelude, attention):
    tag = "sdpa_two_pass_2"
    start = attention.rindex("template <", 0, attention.index("[[kernel]] void " + tag))
    entry = attention.index('template [[host_name("' + tag)
    text = attention[start:attention.index("\n}",start)+2] + "\n" + attention[entry:attention.index(");",entry)+2]
    check(text.count(tag) == 3, "unexpected merge")
    text = text.replace(tag, NAME)
    text = one(text, "threadgroup U outputs[BN * BD];", """constexpr int PITCH = BD + 1;
  constexpr int PLANE = BN * PITCH;
  threadgroup U outputs[PER * PLANE];""")
    text = one(text, """    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);""",
               """    outputs[i * PLANE + simd_lid * PITCH + simd_gid] = o[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < PER; i++) {
    o[i] = simd_sum(outputs[i * PLANE + simd_gid * PITCH + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);""")
    check(text.count("threadgroup_barrier") == 1, "wrong barrier count")
    return prelude + "\n" + text + "\n"


def patch(backend, shader):
    # A disposable native build may opt in by applying the generated diff. Never
    # change the existing library or the merge for compressed or project caches.
    text = one(backend, "    Pipeline yarn,", "    Pipeline planeMerge = nil;\n    Pipeline yarn,")
    text = one(text, '        silu = pipeline(safe,', '''        if (@available(macOS 15.0, iOS 18.0, *)) {
            if (gpu == 's' && [device.name isEqualToString:@"Apple M5 Pro"] &&
                c.yarn_factor == 1.0f && c.layers == 40 && c.heads == 40 && c.kv_heads == 8 &&
                c.hidden == 5120 && c.intermediate == 17408 && device.maxThreadgroupMemoryLength >= 16896) {
                MTLCompileOptions *opt = [MTLCompileOptions new];
                opt.languageVersion = MTLLanguageVersion3_1;
                opt.mathMode = MTLMathModeRelaxed;
                opt.preprocessorMacros = @{@"OSCILLA_SDPA_TK4": @1};
                NSString *src = [NSString stringWithUTF8String:R"planes(''' + shader + ''')planes"];
                NSError *error = nil;
                auto lib = [device newLibraryWithSource:src options:opt error:&error];
                require(lib != nil, "Plane merge library");
                planeMerge = pipeline(lib, @"osc_merge_4planes_d128_bf16");
                require(planeMerge.threadExecutionWidth == 32 && planeMerge.maxTotalThreadsPerThreadgroup >= 1024 &&
                        planeMerge.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength, "Plane merge geometry");
            }
        }
        silu = pipeline(safe,''')
    text = one(text, '            if (p->blocks) {\n                dispatch(pass2,',
               '''            if (p->blocks) {
                const bool planes = !packedCache && !p->prefix && planeMerge && p->blocks == 256;
                dispatch(planes ? planeMerge : pass2,''')
    return "".join(unified_diff(backend.splitlines(True), text.splitlines(True), "a/"+BACKEND, "b/"+BACKEND))


def files(root):
    source = read(root)
    stock, prelude, attention = extract(source)
    shader = candidate(prelude, attention)
    backend = source[BACKEND]
    start = backend.index("unsigned attentionBlocks(")
    config = backend[start:backend.index("\n}",start)+2]
    config += "\nconstexpr unsigned order[] = {"+",".join(map(str,ORDER))+"};\n"
    return {"stock.metal":stock.encode(), "planes.metal":shader.encode(), "config.h":config.encode(),
            "opt-in.diff":patch(backend,shader).encode(), "probe.mm":(HERE/"probe.mm").read_bytes(),
            "build.sh":BUILD.encode()}


def manifest(data):
    return encode(dict(schema=1, revision="a21dc7fac2ce96e5e376af82a3367e11bbeb2167", sources=SOURCES,
                       generator=digest(Path(__file__).read_bytes()), staged={k:digest(v) for k,v in data.items()}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = files(args.engine)
    registration = manifest(payload)
    if args.out:
        args.out.mkdir(mode=0o700, parents=True)
        for name, data in {**payload, "manifest.json":registration}.items():
            with (args.out/name).open("xb") as f:
                f.write(data)
    print(digest(registration))
