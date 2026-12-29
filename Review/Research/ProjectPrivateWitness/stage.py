"""Metadata-only PrivateWitness rendering. Only the coordinator compiles."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
R=HERE.parent
ROOT=R.parent
PINNED={
    "ProjectPrefixJoint/stage.py":"baca2c560e710d612d199c2900554264ad1ed0e971627e0765260db9d9b082cf",
    "ProjectTensorCustody/check.py":"4475a869286ebe14c33fb66b5187c1a3032f44f77607040b83699165d48d2bbb",
}
for key,pin in PINNED.items():
    src=R/key
    if src.resolve()!=src or sha256(src.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed prerequisite "+key)
J=SimpleNamespace(**runpy.run_path(str(R/"ProjectPrefixJoint/stage.py")))
T=SimpleNamespace(**runpy.run_path(str(R/"ProjectTensorCustody/check.py")))
F=SimpleNamespace(**runpy.run_path(str(HERE/"receipt.py")))
D,S,read,check,once,dump=J.D,J.S,J.read,J.check,J.D.D.once,J.dump
CUSTODY="ad49e4418dc5837d0930e611ab1ac44b2b7fdb523169fc514a5b34f8be9e9f20"
SOURCES={"g64":"fa766d5537c03541bfaee6e0e18b6027f7075a72e73576f1371e120d43f3e420",
         "k32":"f82808064ef4eb25791e9a54d8850452fc9246da9f40e9185cf0d2494b606ab9"}
APPLE_SOURCE="ffe823dc808dc6c326bdb8993dc9dde278c09acf70a693ca9718a90edcf79610"
SWITCH={**J.SWITCH,"Alias.mm":["-fobjc-arc"]}
FLAGS=["-DOS_PROJECT_PREFIX_DRAIN","-DOS_PROJECT_PRIVATE_WITNESS=1","-DOS_PROJECT_CREATOR_ROLLBACK=1",
       "-DOS_PROJECT_CREATOR_OWNER=1","-DOS_PROJECT_TENSOR_CUSTODY=1"]


def swift(raw,layout):
    code=raw.decode()
    if layout=="g64":
        code=once(code,"private final class ProjectPlaneBorrow {",
                  "private func projectStride(_ i: Int) -> Int { i % 3 == 0 ? 64 : 4 }\n"
                  "private final class ProjectPlaneBorrow {")
    extra=read(HERE/"Private.swift.in").decode()
    extra=once(extra,"PLAIN_SHA",F.digest(layout))
    extra=once(extra,"CHANGED_SHA",F.digest(layout,True))
    code=once(code,"import Foundation","import Foundation\nimport CryptoKit")
    code=once(code,"out.attachedChat == 0","out.attachedChat == (status == OSC_BRIDGE_CLEAR ? 0 : row * 512)")
    code=once(code,"out.privateFallbackRequired, out.kvShort)",
              "out.privateFallbackRequired, out.kvShort, out.attachedChat)")
    code=once(code,"t.transition == 1","t.transition == 2")
    code=once(code,"68_608 : 37_888","69_120 : 38_400")
    code=once(code,"private func run(_ order: String) throws {",
              "private func run(_ order: String, _ mutation: Bool) throws {")
    code=once(code,'    try need(joint_abort(), "cancel unpublished candidate")','''    let chat = Chat()
    try autoreleasepool { try chat.prepare() }
    try chat.bound {
    try autoreleasepool { try chat.publish() }
    try highWater()
    try need(joint_abort(), "cancel unpublished candidate")''')
    code=once(code,'    print("abort", 600, 2044, 30660, 30720)',
              '''    print("abort", 600, 2044, 30660, 30720)
    print("cancel", 1, 2, 0, 1, 0, 1)
    try chat.audit("cancelled", expected: activeDigest)''')
    code=once(code,'''    try step(proof, 1)
    try need(joint_finish(), "permanent stop")
    print("closed", 2, 1, 0)''','''    let changed = try autoreleasepool { try chat.challenge(mutation) }
    try need(changed == mutation, "content veto")
    if !changed {
        try step(proof, 1)
        try chat.audit("settled", expected: activeDigest)
    }
    var cursor = proof
    try need(pw_finish(changed, &cursor), "detach or quarantine")
    if changed { print("veto", 1, 0, row * 33_792) }
    else { print("detach", 2, 1, row * 512) }
    }
    try chat.release(order, mutation)''')
    code=once(code,"@main\nstruct JointCheck",extra+"\n@main\nstruct PrivateCheck")
    code=once(code,'args.count == 2 && ["mlx_first","metal_first"].contains(args[1])',
              '''args.count == 3 && ["mlx_first","metal_first"].contains(args[1]) &&
                     (args[2] == "retain" || (args[1] == "metal_first" && args[2] == "mutate"))''')
    code=once(code,"OS_PREFIX_JOINT","OS_PRIVATE_WITNESS")
    code=once(code,"try run(args[1])",'try run(args[1], args[2] == "mutate")')
    return code.encode()


def render(combined,layout):
    check(layout in F.ROWS and F.ROWS==D.ROWS,"geometry")
    files=J.render(combined,layout)
    check(D.inputs(files)==J.SOURCES[layout],"public source drift")
    fixture=T.render(ROOT/"Sources/OscillaEngine")
    check(T.pin(fixture)==CUSTODY,"holder source drift")
    for name,data in fixture.items():
        if name in ("test.cpp","SmallUnmap.h","mlx/c/private/array.h","GateFixture.inc"):
            continue
        if name.startswith(("PrefixBridge.","PrefixRegistry.")):
            check(data.endswith(b"\n#else\n"+files[name]+b"#endif\n"),"missing original")
        else:
            check(name not in files or data==files[name],"inconsistent prerequisite")
        files[name]=data
    # Same synthetic authority as the CPU cases. Charge the symbolic model
    # bucket without reserving a nonexistent 8 GiB model.
    gate=fixture["GateFixture.inc"].decode()
    gate=once(gate,"11,8192*MiB,OSC_METRIC_MODEL","11,16384,OSC_METRIC_MODEL")
    gate=once(gate,'? "one" : "two"','? "public-test" : "two"')
    files["GateFixture.inc"]=gate.encode()
    joint=files.pop("Joint.cpp").decode()
    owner=read(HERE/"Owner.cpp.in").decode()
    pattern=D.take(joint,"constexpr size_t stride(size_t i)", "\n} // namespace")
    owner=once(owner,"// JOINT_PATTERN",once(pattern,"actor->ids.data()","actor->owner.prompt.data()"))
    for anchor,first,limit in [
        ("FORWARDER",'extern "C" OscProjectPrefix *joint_observe_create','extern "C" OscProjectPrefix *joint_create'),
        ("VERIFY",'extern "C" bool joint_verify','extern "C" bool joint_abort'),
        ("RECORD",'extern "C" int joint_record','extern "C" bool joint_progress')]:
        owner=once(owner,"// JOINT_"+anchor,D.take(joint,first,limit))
    files["Owner.cpp"]=owner.encode()
    files["Harness.h"]=once(files["Harness.h"].decode(),"bool joint_finish(void);",
                            read(HERE/"Private.h.in").decode()).encode()
    files["Harness.mm"]=once(files["Harness.mm"].decode(),"joint_device_peak()", "pw_public_peak()").encode()
    files["Alias.mm"]=read(HERE/"Alias.mm")
    files["Run.swift"]=swift(files["Run.swift"],layout)
    check(all(Path(k).name==k for k in files) and b"SmallUnmap" not in files["PrefixDrain.cpp"] and
          b"joint_finish" not in files["Run.swift"] and b"FakeArray" not in files["Owner.cpp"],"bad overlay")
    return files


def inventories(combined):
    return {k:D.inputs(render(combined,k)) for k in F.ROWS}


def products():
    J.products()
    src=S.DEP/"mlx-swift/Source"
    check(T.inspect_sources(src,ROOT.parent/"project-combined")==APPLE_SOURCE,"MLX anchor")
    read(src/"MLX/MLXArray+Init.swift","8f633fa87187e79c0b14485fb816f8bf1f0a0a9a54e276696d4dea4b5c44a3c5")
    read(src.parent/"Package.swift","17af98f4c0160e0fb4ea38d7efb05bd86309b15a673fd6145e17269a14bc4115")


def compile_one(d,layout,*,typecheck):
    """For the coordinator only. Use a fresh, empty directory."""
    files=render(ROOT.parent/"project-combined",layout)
    check(D.inputs(files)==SOURCES[layout] and d.resolve()==d and not any(d.iterdir()),"inputs")
    products()
    D.materialize(files,d)
    env={k:os.environ[k] for k in ("HOME","TMPDIR","PATH","LANG","DEVELOPER_DIR") if k in os.environ}
    env["CLANG_MODULE_CACHE_PATH"]=str(d/"cache")
    def run(*args):
        subprocess.run(args,cwd=d,env=env,check=True,timeout=90)
    target=["-target","arm64-apple-macos14.0"]
    private=["-DMLX_USE_ACCELERATE","-DACCELERATE_NEW_LAPACK","-D_METAL_",'-DMLX_VERSION="0.32.0"']
    for folder in ("mlx","mlx-c","fmt/include","metal-cpp","json/single_include/nlohmann"):
        private.extend(["-I",S.CMLX.parent/folder])
    objs=[]
    for unit in sorted(k for k in files if k.endswith((".cpp",".mm"))):
        obj=unit+".o"
        cxx=["-std=gnu++20",*private] if unit in ("TensorCustody.cpp","Owner.cpp") else ["-std=c++17"]
        run("/usr/bin/clang++",*target,*cxx,"-O2",*FLAGS,"-DTEST_ROW="+str(F.ROWS[layout]),"-I",d,
            *SWITCH.get(unit,()),unit,*(["-fsyntax-only"] if typecheck else ["-c","-o",obj]))
        objs.append(obj)
    swift=["/usr/bin/swiftc",*target,"-parse-as-library","-swift-version","5",FLAGS[0],"-O",
           "-module-cache-path",d/"SwiftModules","-I",S.LIB,"-I",d,"-Xcc","-I"+str(S.CMLX),
           "-module-name","PrivateWitness","Run.swift"]
    if typecheck:
        run(*swift,"-typecheck")
    else:
        (d/S.BUNDLES[0]).symlink_to(S.LIB/S.BUNDLES[0])
        run(*swift,*objs,*(S.LIB/(name+".o") for name in D.SWIFT),"-lc++","-Xlinker","-dead_strip",
            "-Xlinker","-rpath","-Xlinker","/usr/lib/swift","-framework","Foundation",
            "-framework","Metal","-framework","Accelerate","-framework","CryptoKit","-o","private-witness")
    check(all(read(d/k)==v for k,v in files.items()),"source changed during compiler invocation")
    products()
    return {"source":D.inputs(files),"exe":None if typecheck else J.sha(read(d/"private-witness"))}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--sources",type=Path)
    action.add_argument("--check",action="store_true",help="coordinator only, syntax and Swift types")
    args=parser.parse_args()
    if args.sources:
        result=inventories(args.sources.resolve(strict=True))
        check(result==SOURCES,"source pins")
    else:
        result={}
        for key in F.ROWS:
            with TemporaryDirectory(prefix="private-witness-") as tmp:
                result[key]=compile_one(Path(tmp).resolve(),key,typecheck=True)
    print(dump(result).decode(),end="")
