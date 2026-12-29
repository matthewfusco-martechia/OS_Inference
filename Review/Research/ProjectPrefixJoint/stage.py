"""Assemble the exact lifetime fixture. Default is a compiler check only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
R = HERE.parent
ROOT = R.parent
PARENTS = {
    "ProjectPrefixDevice/stage.py":"09ba0ab2eae066bd2a129a83c4714c30a14400c9613cbd218213b6ffb55dfcff",
    "ProjectPrefixDevice/probe.py":"fbb024dab5ccda52f3fd1ab85234a6dd67eb1fe49593b724f225aea357da7fc9",
    "ProjectPrefixDevice/typecheck.json":"d0df0934735f94f1efc30228514c82fb9d3533a4cfad4d0ceb5914d2f1b8d35a",
    "ProjectPrefixBridge/stage.py":"7de13d5b917753e17c1eb1ec49fd87f314eacf206aa4257078e4c4cfa6cd0b32",
    "ProjectPrefixBridge/typecheck.json":"7e492911dc3c347a770e17bcb9f83c357ee91bcee146cf3a561b2ab91c4ef312",
}
for path, digest in PARENTS.items():
    source = R/path
    if source.resolve()!=source or sha256(source.read_bytes()).hexdigest()!=digest:
        raise ValueError("changed prerequisite "+path)
D = SimpleNamespace(**runpy.run_path(str(R/"ProjectPrefixDevice/stage.py")))
S, check, read, sha, dump = D.S, D.check, D.read, D.sha, D.canonical
B = D.module(R/"ProjectPrefixBridge/stage.py",PARENTS["ProjectPrefixBridge/stage.py"])
BRIDGE = json.loads(read(R/"ProjectPrefixBridge/typecheck.json"))["inventories"]
DEVICE = {k:v["source"] for k,v in json.loads(read(R/"ProjectPrefixDevice/typecheck.json")).items()}
SOURCES = {"g64":"c48b772b007ae48f3b7c4aa843195f455dceac1555dbd69e7ffd351d1f207c17",
           "k32":"f2e28132e23c9f8814cfdc3b6b86948262b612830dde32a9f5187938ae23b84f"}
SWITCH = {"K32.cpp":["-Dosc_project_budget=osc_project_budget_k32"],
          "PrefixBridge.cpp":["-Dosc_prefix_create_observed=joint_observe_create"],
          "Harness.mm":["-fobjc-arc"]}


def render(combined, layout):
    check(layout in D.ROWS,"unsupported identity")
    full = B.sources(combined,layout)
    check(B.D["pin"](full)==BRIDGE[layout],"bridge inventory")
    files = D.render(combined,layout)
    check(D.inputs(files)==DEVICE[layout],"device inventory")
    # Extract the actual policy, registry and gate verbatim. The metadata-only
    # ProjectPrefix translation unit stays exactly as in PrefixDevice.
    for unit in ("MemoryEnvelope","AdmissionMetrics","WidthAdmission","LiveAdmission",
                 "PrefixDrain","PrefixRegistry","PrefixBridge"):
        for suffix in (".cpp",".h"):
            key = unit+suffix
            data = full[B.core+("include/" if suffix==".h" else "")+key]
            check(key not in files or files[key]==data,"inconsistent observer")
            files[key] = data
    check(sha(files["OscillaProjectBudget.h"])==B.W["API"],"budget API")
    files["ProjectBudget.cpp"] = read(ROOT/B.core/"ProjectBudget.cpp",B.W["STOCK"])
    files["K32.cpp"] = B.W["budget"](files["ProjectBudget.cpp"])
    for key in ("Harness.h","Joint.cpp"):
        files[key] = read(HERE/key)

    once = D.D.once
    mm = files["Harness.mm"].decode()
    mm = once(mm,"constexpr size_t count=512;",
              "constexpr size_t count=30720;\nuint64_t devicePeak=0;")
    copied = D.take(mm,"    bool copy() const {",'extern "C" void *fixture_wrap')
    files["Harness.mm"] = once(mm,copied,"    "+read(HERE/"Copy.mm.in").decode()+"\n").encode()
    body = D.take(files["Run.swift"].decode(),"import Foundation","private func snapshot(")
    body = once(body,"let capacity = 512","let capacity = 30720")
    body = once(body,"init(_ key: OscPrefixKey, _ handle: OpaquePointer) throws {","init() throws {")
    body = once(body,"fixture_create(handle, key)","joint_create()")
    body = once(body,"func prepare(_ key: OscPrefixKey, _ handle: OpaquePointer) throws {",
                "func prepare() throws {")
    body = once(body,"Mapping(key, handle)","Mapping()")
    body = once(body,'bytes.allSatisfy { $0 == UInt8(i+1) }, "MLX value"',
                'joint_verify(i, bytes.baseAddress, bytes.count), "MLX pattern or padding"')
    body = "import Darwin\n"+body+once(read(HERE/"Verify.swift.in").decode(),
                                       "JOINT_ROW",str(D.ROWS[layout]))
    check("osc_prefix_take" not in body and "osc_prefix_watch(" not in body and
          "fixture_create(" not in body and "fixture_create(" not in files["Harness.mm"].decode(),
          "unexpected independent owner")
    files["Run.swift"] = body.encode()
    return files


def inventories(combined):
    return {k:D.inputs(render(combined,k)) for k in D.ROWS}


def products():
    # Release object and module inventory, no package resolution or source checkout.
    check(sha(S.compact(S.inventory()))==S.INPUTS_PIN,"Release products")


def compile_one(d,layout,*,typecheck):
    files = render(ROOT.parent/"project-combined",layout)
    check(D.inputs(files)==SOURCES[layout],"joint source drift")
    D.materialize(files,d)
    target = ["-target","arm64-apple-macos14.0"]
    env = {k:os.environ[k] for k in ("HOME","TMPDIR","PATH","LANG","DEVELOPER_DIR") if k in os.environ}
    env["CLANG_MODULE_CACHE_PATH"] = str(d/"cache")
    def run(*argv):
        subprocess.run(argv,cwd=d,env=env,check=True,timeout=90)
    flag = "-DOS_PROJECT_PREFIX_DRAIN"
    objs = []
    for unit in sorted(k for k in files if k.endswith((".cpp",".mm"))):
        obj = unit+".o"
        run("/usr/bin/clang++",*target,"-std=c++17","-O2",flag,"-DTEST_ROW="+str(D.ROWS[layout]),
            "-I",d,*SWITCH.get(unit,()),unit,*(["-fsyntax-only"] if typecheck else ["-c","-o",obj]))
        objs.append(obj)
    swift = ["/usr/bin/swiftc",*target,"-parse-as-library","-swift-version","5",flag,"-O",
             "-module-cache-path",d/"SwiftModules","-I",S.LIB,"-I",d,"-Xcc","-I"+str(S.CMLX),
             "-module-name","PrefixJoint","Run.swift"]
    if typecheck:
        run(*swift,"-typecheck")
    else:
        (d/S.BUNDLES[0]).symlink_to(S.LIB/S.BUNDLES[0])
        run(*swift,*objs,*(S.LIB/(name+".o") for name in D.SWIFT),"-lc++",
            "-Xlinker","-dead_strip","-Xlinker","-rpath","-Xlinker","/usr/lib/swift",
            "-framework","Foundation","-framework","Metal","-framework","Accelerate","-o","prefix-joint")
    check(all(read(d/k)==v for k,v in files.items()),"source drift")
    return {"source":D.inputs(files),"exe":None if typecheck else sha(read(d/"prefix-joint"))}


def verify():
    products()
    out = {}
    for layout in D.ROWS:
        with TemporaryDirectory(prefix="prefix-check-") as tmp:
            out[layout] = compile_one(Path(tmp).resolve(),layout,typecheck=True)
    products()
    return out


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sources",type=Path,help="render only, given the original pinned combined tree")
    args = p.parse_args()
    if args.sources is not None:
        output = inventories(args.sources.resolve(strict=True))
        check(output==SOURCES,"source pin")
    else:
        output = verify()
    print(dump(output).decode(),end="")
