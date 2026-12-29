"""Isolate K32/V64 in the synthetic 32K combined reader. No installed paths change."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEN = {
    "ProjectBackgroundProbe/stage.py":"4f0a257e23506bc80e9881c371070ccee1ad124d6e5f1acceb655d5dffbbf983",
    "ProjectSelective/stage.py":"43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883",
    "ProjectG32Metal/stage.py":"8c249f43a33f157e0138fcfec505309873f591947d86e5f0355267a3d9f5fe64",
}
PROFILE = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-k32v64-shared-v1"
ORIGINAL = PROFILE.replace("k32v64-shared","g64")
PLAN = "3965d14a19e323d69a19411d5b152c820e12cbfa34c0f12f0c04918c3031be38"
KERNEL = "4435d7d6ad0c4e540e502d295e4173dcaa62f9e7bed2ef7f162791aafe54f4be"
APPEND = "18403151971e3752acdaf9e94b457409a865c66ce18c30a634a4f3f830ab30b3"
CORE = "Sources/OscillaEngine/"


def digest(data):
    return sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def trusted(path, pin):
    require(path.resolve() == path and path.is_file() and digest(path.read_bytes()) == pin,
            "unknown generator or input")
    return path


G, S, M = (runpy.run_path(str(trusted(HERE.parent/k,v))) for k,v in GEN.items())
encode, read, once = (G[k] for k in ("encode","read","once"))


def commands():
    """Exactly the previous 14 schedules on the three previously scored prompts."""
    path = ROOT/"docs/prefill/project-cycle2/evidence/c-smoke-32704-01/data/plan.json"
    plan = json.loads(trusted(path,PLAN).read_bytes())
    rows = plan["commands"]
    require(len(rows)==14 and plan["profile_label"] == ORIGINAL, "wrong smoke parent")
    for i,row in enumerate(rows):
        require(row[:2] == ["combined",f"32704-smoke-{i:03d}"], "unexpected parent label")
        row[1] = f"32704-sharedk32-{i:03d}"
    return rows


def reader(src):
    # QuantizedKVCache is only the owner of six arrays and a local cursor.
    # The project's absolute offset remains separate in ProjectLayer.
    src = once(src,"8 * 2 * (64 + 4 + 4)", "8 * (64 + 8 + 8 + 64 + 4 + 4)")
    src = once(src,"[(16, .uint32), (2, .bfloat16), (2, .bfloat16)]",
               """[
    (16, .uint32), (4, .bfloat16), (4, .bfloat16),
    (16, .uint32), (2, .bfloat16), (2, .bfloat16)
]

private func projectStride(_ index: Int) -> Int {
    index % 3 == 0 ? 64 : (index % 6 < 3 ? 8 : 4)
}""")
    for var in ("$0","index","i"):
        src = once(src, f"rowLayout[{var} % 3]",f"rowLayout[{var} % 6]")
    src = once(src,"(index % 3 == 0 ? 64 : 4)","projectStride(index)")
    src = once(src,"let stride = index % 3 == 0 ? 64 : 4","let stride = projectStride(index)")
    update = trusted(HERE/"Append.swift.in", APPEND).read_text().rstrip()
    src = once(src,"        let (k, v) = packed.updateQuantized(keys: keys, values: values)\n"
                    "        offset = shared + packed.offset",update)
    src = once(src,"groupSize: packed.groupSize, bits: packed.bits",
               "groupSize: base == 0 ? 32 : 64, bits: 4")
    # The short private chat cannot use the stock single-group-size writer.
    src = once(src,"""            layers = (0..<40).map { _ in privateCache(capacity: pitch) }
        } else {
            layers = try (0..<40).map {
                try ProjectLayer(layer: $0, project: project, shared: shared, capacity: pitch)
            }
        }""","""        }
        layers = try (0..<40).map {
            try ProjectLayer(layer: $0, project: project, shared: shared, capacity: pitch)
        }""")
    require("packed.updateQuantized" not in src and "packed.groupSize" not in src
            and src.count("privateCache(capacity:")==2, "single-width path survived")
    return src


def compose(combined):
    root = Path(combined).resolve(strict=True)
    files = G["inventory"](root)
    build = read(root/G["BUILD"])
    parent = digest(encode(G["hashes"]({**files,G["BUILD"]:build}))[:-1])
    require(parent == G["NATIVE"], "combined inventory drift")

    def patch(name,old,new):
        files[name] = once(files[name].decode(),old,new).encode()

    # Reproduce the entire K32 long-context Metal header used in K32-02.
    h = M["KERNEL"]
    require(digest(files[h]) == M["PINS"][h], "changed long context header")
    old = files[h].decode()
    files[h] = S["kernel"](old,M["_metal"](old),32).encode()
    require(digest(files[h]) == KERNEL, "different K32 kernel")
    patch(M["BACKEND"], "size(c.kv_heads*2,2),size(32)", "size(c.kv_heads*2,3),size(32)")
    # Both project-aware attention kernels need narrow keys in public AND private rows.
    proj = CORE+"Metal/ProjectAttention.hpp"
    key = b"float4 key = osc_unpack4(project ? pkc : kc,"
    require(files[proj].count(key)==2, "expected generic and grouped project attention")
    files[proj] = files[proj].replace(key,key.replace(b"osc_unpack4",b"osc_unpack_narrow"))
    for source in (M["ENGINE"],CORE+"ProjectPrefix.cpp"):
        patch(source,"i % 3 == 0 ? 64 : 4","i % 3 == 0 ? 64 : (i % 6 < 3 ? 8 : 4)")
    for source in (CORE+"ProjectPrefix.cpp",CORE+"ProjectBudget.cpp",G["HOST"]+"/AdmissionContract.swift"):
        patch(source,"2 * (64 + 4 + 4)", "(64 + 8 + 8 + 64 + 4 + 4)")
    patch(CORE+"ProjectBudget.cpp","Every scale plane stores four bytes per head and row across eight heads.",
          "Value scales still need the largest alignment of 512 rows for 16 KiB pages.")
    files[G["READER"]] = reader(files[G["READER"]].decode()).encode()
    patch(G["HOST"]+"/StopContract.swift","let rowBytes = 46_080","let rowBytes = 48_640")
    patch(G["ENTRY"],ORIGINAL,PROFILE)
    schedule = commands()
    # Disable any unregistered mode before touching a model or grant.
    allow = ",\n        ".join(json.dumps(cmd) for cmd in schedule)
    patch(G["CONTRACT"],'    let receipt = env["OS_PROJECT_COMBINED_ACK"]',
          '    let allowed: [[String]] = [\n        '+allow+'''\n    ]
    guard args.count >= 4, args[2] == "32704", allowed.contains(Array(args.dropFirst(3))),
          profile == "'''+PROFILE+'''", env["OS_REQUIRE_POWER"] == "1",
          env["OS_PROJECT_COMBINED_ACK"] == "1" else {
        throw EngineError("Unregistered K32 shared-history command")
    }
    let receipt = env["OS_PROJECT_COMBINED_ACK"]''')
    builder = G["builder"](build).decode()
    builder = once(builder,"-DOS_PROJECT_BACKGROUND_RELEASE ","")
    builder = once(builder,'set -- "$xroot" background combined','set -- "$xroot" sharedkeys combined')
    files["build.sh"] = builder.encode()
    return files, dict(schema=1,source_sha256=parent, revision=G["BASE"], execution=PROFILE,
        source_plan=PLAN,commands=schedule,cache=dict(key=32,value=64,bits=4,row=48640),
        helpers={**GEN,"stage.py":digest(read(HERE/"stage.py")),"Append.swift.in":APPEND},
        files=G["hashes"](files))


def check(combined,out):
    files,manifest = compose(combined)
    out = Path(out).absolute()
    require(out.resolve()==out and read(out/"stage.json")==encode(manifest),"different manifest")
    require(G["inventory"](out)=={k:v for k,v in files.items() if k!="build.sh"}
            and read(out/"build.sh")==files["build.sh"],"different staged sources")
    return manifest


def stage(combined,out):
    out = Path(out).absolute()
    require(out.resolve()==out and ".build" in out.parent.parts, "new private .build subdirectory required")
    files,manifest = compose(combined)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,raw in {**files,"stage.json":encode(manifest)}.items():
        dest=out/name
        dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with dest.open("xb") as f:
            f.write(raw)
    return check(combined,out)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--combined",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    os.umask(0o077)
    if args.check:
        require(args.out is not None,"missing output directory")
        result=check(args.combined,args.out)
    elif args.out:
        result=stage(args.combined,args.out)
    else:
        result=compose(args.combined)[1]
    print(digest(encode(result)))
