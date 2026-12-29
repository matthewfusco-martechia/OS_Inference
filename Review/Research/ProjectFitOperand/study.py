"""Coordinator-only build and single use. Replay never loads MLX, Metal or Xcode."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
import subprocess

HERE=Path(__file__).resolve().parent
REVIEW="ade1e154cf5992075d39297855adac6eeadc0473f3f97d18ec30f2ea06904c95"
reviewer=HERE/"review.py"
if reviewer.resolve()!=reviewer or sha256(reviewer.read_bytes()).hexdigest()!=REVIEW:
    raise ValueError("changed review")
R=runpy.run_path(str(reviewer))
S=R["S"]
read,check,save,digest,encode=(S[k] for k in ("read","check","save","digest","encode"))
replay=R["replay"]
FLAGS=("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")


def queue():
    check(all(os.environ.get(k)=="1" for k in FLAGS),"exclusive supervised AC queue required")


def filehash(path):
    h=sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()


def source(slot,xcode,root):
    files,pin=S["generate"](root)
    check(pin==R["STAGE"],"not the registered source")
    for k,v in files.items():
        check(read(slot/k)==v,"stage drift")
    lib=xcode/"Build/Products/Release"
    dep=xcode/"SourcePackages/checkouts"
    check(filehash(dep/"mlx-swift/Source/Cmlx/mlx-generated/quantized.cpp")==S["H"]["QUANTIZED"],
          "different MLX quantization")
    objects=S["releases"]()
    check(all(filehash(lib/k)==v for k,v in objects.items()),"different Release objects")
    return lib,dep,list(files)


def identity(slot):
    binary=slot/"operand"
    check(os.access(binary,os.X_OK),"not executable")
    return encode(R["plan"](digest(read(binary)),digest(read(Path(__file__).resolve()))))


def build(slot,xcode,root):
    queue()
    lib,dep,names=source(slot,xcode,root)
    check({p.name for p in slot.iterdir()}==set(names),"reused slot")
    (slot/"Modules").mkdir(mode=0o700)
    headers=slot/"headers"
    headers.mkdir(mode=0o700)
    shims=dep/"swift-numerics/Sources/_NumericsShims/include/_NumericsShims.h"
    yyjson=dep/"yyjson/src/yyjson.h"
    save(headers/"module.modulemap",(f'module yyjson {{header "{yyjson}" export *}}\n'
         f'module _NumericsShims {{header "{shims}" export *}}\n').encode())
    bundles=list(lib.glob("*.bundle"))
    check(bundles and all(p.is_dir() for p in bundles),"missing release bundle")
    for path in bundles:
        (slot/path.name).symlink_to(path)
    cmd=["/usr/bin/xcrun","swiftc","-target","arm64-apple-macos15.0","-parse-as-library",
         "-swift-version","5","-O","-whole-module-optimization","-package-name","BaselineBench",
         "-module-name","FitOperand","-module-cache-path","Modules","-I",lib,"-I",headers,
         "-Xcc","-I"+str(dep/"mlx-swift/Source/Cmlx/include"),
         "Probe.swift","Sources.swift","Identity.swift",*[lib/k for k in S["OBJECTS"]],
         "-Xlinker","-dead_strip","-Xlinker","-rpath","-Xlinker","/usr/lib/swift","-lc++",
         "-framework","Foundation","-framework","Metal","-framework","Accelerate","-o","operand"]
    subprocess.run(cmd,cwd=slot,check=True)
    source(slot,xcode,root)
    raw=identity(slot)
    (slot/"data").mkdir(mode=0o700)
    save(slot/"data/plan.json",raw)
    return digest(raw)


def once(slot,xcode,root,pin):
    queue()
    check(R["stamp"](pin),"invalid pin")
    lib,_,_=source(slot,xcode,root)
    check(all((slot/p.name).is_symlink() and (slot/p.name).resolve()==p.resolve()
              for p in lib.glob("*.bundle")),"wrong release bundle")
    base=slot/"data"
    check(base.resolve()==base and {p.name for p in base.iterdir()}=={"plan.json"} and
          read(base/"plan.json",pin)==identity(slot),"spent attempt or drift")
    env={k:os.environ[k] for k in (*FLAGS,"TMPDIR","HOME","PATH") if k in os.environ}
    env["OS_FIT_OPERAND"]=R["STAGE"]
    save(base/"attempt.json",encode(R["attempt"](pin)))
    record=dict(pin=pin,exit=-1,stderr=False,state="launch",response=None)
    try:
        proc=subprocess.run([slot/"operand"],cwd=slot,env=env,capture_output=True,timeout=120)
        record.update(exit=proc.returncode,stderr=bool(proc.stderr),state="host")
        if proc.returncode==0 and not proc.stderr:
            record["state"]="response"
            response=R["parse"](proc.stdout)
            # Preserve only the fixed synthetic inventory even on incorrect arithmetic.
            if safe(response,R["answer"](R["F"]["PATHS"][1])):
                record.update(state="captured",response=response)
        source(slot,xcode,root)
        check(read(base/"plan.json",pin)==identity(slot),"post-launch drift")
    except subprocess.TimeoutExpired:
        record.update(state="timeout")
    except (OSError,ValueError,KeyError,TypeError):
        record.update(state="invalid")
    raw=encode(record)
    save(base/"result.json",raw)
    return R["seal"](pin,raw)


def safe(got,model):
    if type(got) is not type(model):
        return False
    if type(model) is dict:
        return got.keys()==model.keys() and all(safe(got[k],v) for k,v in model.items())
    if type(model) is list:
        return len(got)==len(model) and all(safe(a,b) for a,b in zip(got,model))
    if type(model) is int and model<2**32:
        return 0<=got<2**32
    if R["stamp"](model):
        return bool(R["stamp"](got))
    return got==model


if __name__=="__main__":
    os.umask(0o077)
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="op",required=True)
    for name in ("build","run","replay"):
        p=sub.add_parser(name)
        p.add_argument("folder",type=Path)
        if name!="replay":
            p.add_argument("--xcode",type=Path,required=True)
            p.add_argument("--root",type=Path,default=S["ROOT"])
        if name!="build":
            p.add_argument("--pin",required=True)
        if name=="replay":
            p.add_argument("--evidence",required=True)
    a=cli.parse_args()
    if a.op=="build":
        print(build(S["slot"](a.folder),a.xcode.resolve(),a.root))
    else:
        if a.op=="run":
            stamp=once(S["slot"](a.folder),a.xcode.resolve(),a.root,a.pin)
            print(stamp,flush=True)
            data=S["slot"](a.folder)/"data"
        else:
            stamp,data=a.evidence,a.folder
        print(encode(replay(data,a.pin,stamp)).decode(),end="")
