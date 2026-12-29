"""Render the one-case ABBA overlay in memory or into a new private slot."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
G_PIN = "4f0a257e23506bc80e9881c371070ccee1ad124d6e5f1acceb655d5dffbbf983"
G_PATH = HERE.parent / "ProjectBackgroundProbe/stage.py"
if G_PATH.resolve() != G_PATH or sha256(G_PATH.read_bytes()).hexdigest() != G_PIN:
    raise ValueError("unexpected staging helpers")
G = runpy.run_path(str(G_PATH))
read, encode, digest, once, require = (G[k] for k in ("read", "encode", "digest", "once", "require"))
ARMS = ["base","clear","clear","base"]
OBJECTS = ("Cmlx ComplexModule Crypto EventSource Hub HuggingFace InternalCollectionsUtilities Jinja "
           "MLX MLXLLM MLXLMCommon MLXNN MLXOptimizers Numerics OrderedCollections OscillaKernels "
           "RealModule Tokenizers _NumericsShims yyjson").split()
PIN = "5e65ecee1d6eefdb3c69107c5f3a86c4cbb1ccb4e86239a812f3fcb45351fcd1"
PARENT = HERE.parents[1] / "docs/prefill/project-cycle2/evidence/c-screen-32704-01"


def commands():
    raw = read(PARENT / "data/plan.json")
    require(digest(raw) == PIN, "parent plan")
    cmd = json.loads(raw)["commands"][24]
    require(cmd == ["combined","32704-screen-024","natural","1","1","decode-8",
                    "agent_a","agent_b","chat_long"], "parent case")
    return [[cmd[0],f"32704-drain-{i:03d}",*cmd[2:]] for i in range(4)]


def reader(src):
    src = once(src, "    private let cacheBudget: UInt64", """    private let cacheBudget: UInt64
    #if OS_PROJECT_RECEIVER_DRAIN
    var receiverDrain: ReceiverDrain?
    #endif""")
    tail = "        let tail = try ProjectTail(project: mapping, shared: shared, rows: prompt.count + limit - shared,"
    src = once(src, tail, """        #if OS_PROJECT_RECEIVER_DRAIN
        guard let observer = receiverDrain else { throw EngineError("Missing receiver observer") }
        if agent == 1 {
            guard paused == 0, authorization != nil, reuse, audit, !creating,
                  matched == 30660, shared == matched, shareable == matched, spec.width == 2044,
                  prompt.count == 32704, limit == 64, cacheBudget == 2560 << 20,
                  let current = project, current === mapping, current.capacity == 30720,
                  branches.count == 2, let a = branches[0], let t = branches[2],
                  a.prefixUsed == matched, a.capacity == 2560, a.privateRows == 2064,
                  t.prefixUsed == 0, t.capacity == 1536, t.privateRows == 1030 else {
                throw EngineError("Different held state")
            }
            try observer.prepare()
            try checkpoint()
        }
        #endif
""" + tail)
    end = "                Memory.clearCache()\n                try boundary(range.upperBound)"
    return once(src, end, """                #if OS_PROJECT_RECEIVER_DRAIN
                if agent == 1 { try observer.existingBoundary(range) }
                else { Memory.clearCache() }
                #else
                Memory.clearCache()
                #endif
                try boundary(range.upperBound)""")


def contract(src):
    # Neither the controller nor a timing callback can switch the arm mid-request.
    src = once(src, "    let root = URL(fileURLWithPath: args[1]),", """    #if OS_PROJECT_RECEIVER_DRAIN
    let observer = try ReceiverDrain(args, env: env)
    #endif
    let root = URL(fileURLWithPath: args[1]),""")
    src = once(src, "    let trial = try CombinedRun(", """    #if OS_PROJECT_RECEIVER_DRAIN
    reader.receiverDrain = observer
    #endif
    let trial = try CombinedRun(""")
    src = once(src, "            let row: CombinedRecord = [", "            var row: CombinedRecord = [")
    src = once(src, "            try emit(row)", """            #if OS_PROJECT_RECEIVER_DRAIN
            if sequence == 0 {
                guard let observer = reader.receiverDrain else { throw EngineError("Missing counters") }
                row["receiver_drain"] = try observer.report(clock)
            }
            #endif
            try emit(row)""")
    template = read(HERE/"ReceiverDrain.swift.in").decode()
    return src + "\n" + once(template, "// REGISTERED COMMANDS", ",\n            ".join(
                                json.dumps(c) for c in commands())) + "\n"


def builder(original):
    # Keep the pinned combined toolchain recipe. No background-release path.
    raw = once(G["builder"](original).decode(), "-DOS_PROJECT_BACKGROUND_RELEASE", "-DOS_PROJECT_RECEIVER_DRAIN")
    raw = once(raw, 'set -- "$xroot" background combined', 'set -- "$xroot" drain combined')
    names = original.decode().split("for name in ")[1].split("; do")[0].replace("\\\n","").split()
    require(names == OBJECTS, "Release list")
    function = '''inventory() {
    python3 -I -B -S - "$lib" "$1" <<'PY'
from hashlib import sha256
from pathlib import Path
import json, sys
def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()
items = {x:digest(Path(sys.argv[1])/(x+".o")) for x in OBJECT_NAMES}
if sys.argv[2]=="before":
    with Path("release-pre.json").open("x") as f:
        json.dump(items,f,sort_keys=True)
else:
    if items != json.loads(Path("release-pre.json").read_bytes()):
        raise ValueError("Release inputs changed during build")
    receipt = dict(schema=1, stage=digest(Path("stage.json")), objects=items, binary=digest(Path("project-probe")))
    with Path("build.json").open("x") as f:
        f.write(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\\n")
PY
}
inventory before
'''.replace("OBJECT_NAMES",repr(OBJECTS))
    raw = once(raw, "objs=()", function+"objs=()")
    return once(raw, 'shasum -a 256 "$out/project-probe"', 'inventory after\nshasum -a 256 "$out/project-probe"').encode()


def compose(combined):
    combined = Path(combined).resolve(strict=True)
    files = G["inventory"](combined)
    script = read(combined/G["BUILD"])
    require(digest(encode(G["hashes"]({**files,G["BUILD"]:script}))[:-1]) == G["NATIVE"],
            "combined inventory drift")
    files[G["READER"]] = reader(files[G["READER"]].decode()).encode()
    files[G["CONTRACT"]] = contract(files[G["CONTRACT"]].decode()).encode()
    files["build.sh"] = builder(script)
    manifest = dict(schema=1, parent=PIN, revision=G["BASE"], native=G["NATIVE"], helper=G_PIN,
                    sources={n:digest(read(HERE/n)) for n in ("stage.py","ReceiverDrain.swift.in")},
                    commands=commands(), arms=ARMS, files=G["hashes"](files))
    return files,manifest


def private(out):
    path = Path(out).absolute()
    require(path.resolve()==path and ".build" in path.parent.parts,"new, canonical .build slot required")
    return path


def check(combined,out):
    out = private(out)
    files,manifest = compose(combined)
    require(read(out/"stage.json")==encode(manifest) and read(out/"build.sh")==files.pop("build.sh") and
            G["inventory"](out)==files,"stale stage")
    return manifest


def stage(combined,out):
    out = private(out)
    files,manifest = compose(combined)
    out.mkdir(mode=0o700,exist_ok=False)
    for name,raw in {**files,"stage.json":encode(manifest)}.items():
        path = out/name
        path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    return check(combined,out)


def validate(build,pin):
    def sha(s):
        return type(s) is str and len(s)==64 and set(s)<=set("0123456789abcdef") and s!="0"*64
    require(type(build) is dict and set(build)=={"stage","schema","objects","binary"} and
            type(build["schema"]) is int and build["schema"]==1 and build["stage"]==pin and
            type(build["objects"]) is dict and set(build["objects"])==set(OBJECTS) and
            all(map(sha,build["objects"].values())) and sha(build["binary"]),"bad build record")
    return build


def receipt(combined,out):
    out = private(out)
    pin = digest(encode(check(combined,out)))
    raw = read(out/"build.json")
    build = validate(json.loads(raw),pin)
    require(raw==encode(build) and digest(read(out/"project-probe"))==build["binary"],"stale executable")
    return build


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--combined",required=True,type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.check:
        require(args.out is not None,"missing slot")
        print(encode(receipt(args.combined,args.out)).decode(),end="")
    else:
        manifest = stage(args.combined,args.out) if args.out else compose(args.combined)[1]
        print(digest(encode(manifest)))
