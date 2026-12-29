"""Offline stage and link for the M5 clock study. No child inference here."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STAGE="aeedc73b8d9edaefc8d2abd2ceec94055aa0b74fdaef04aba64411b95c94da66"
NATIVE="b3c8a790e58888557ef3eb454f5df8d12c6042aa08b1a724f78c4d351dbab983"
INCLUDES="ae9022fad0183354cbd295532e03915120917152d43c8e4d0921e6c3035d6883"
READER="0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c"
BASE="Sources/OscillaEngine/"
KIT="Apps/BaselineBench/Sources/OscillaSessionKit/"
PY="venv/bin/python"
STEPS=("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")
RPATH="@loader_path/../build/bin"
SOURCES=("Engine.cpp","Checkpoint.mm","PromptProjection.cpp","ProjectBudget.cpp","ProjectPrefix.cpp","Metal/MetalBackend.mm")


def require(ok,why):
    if not ok:
        raise ValueError(why)


def raw(o):
    return (json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    require(p.is_file() and p.resolve()==p and 0<p.stat().st_size<=128<<20,"different file")
    return p.read_bytes()


def write(p,data):
    p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    require(p.resolve()==p,"redirected output")
    with p.open("xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def helper(rel,pin):
    p=HERE.parent/rel
    require(sha(read(p))==pin,"helper changed")
    return runpy.run_path(str(p))


S=helper("ProjectBackendClocks/stage.py","26f27015418c5c390c9c28e25a2654d21b155ce758e64b69f47e3385bd7e9adf")
A=helper("ProjectActivationCounts/stage.py","4c188cf475f04b65aba52b83fd174d98fc5f5a1d2bd1fd3390184340409c6045")
R=helper("ProjectBackendObserver/replay.py","42233fdc8122af86a30fca43533a6d0b0c929927387b2a974e4377e08651d36f")


def settings(keys):
    objects=sorted(k for k in keys if k.startswith("lib/") and k.endswith(".o"))
    require(len(objects)==21 and "lib/OscillaEngine.o" not in keys and "lib/OscillaCore.o" in objects,
            "duplicate engine or dropped dependency")
    steps=[]
    engine=[]
    for rel in SOURCES:
        dest="objects/"+Path(rel).name+".o"
        steps.append(["clang++","-target","arm64-apple-macos14.0","-O3","-std=c++17","-DNDEBUG",
                      "-I"+BASE+"include","-fvisibility=hidden"]+(["-fobjc-arc"] if rel.endswith(".mm") else [])+
                     ["-c",BASE+rel,"-o",dest])
        engine.append(dest)
    flags=["swiftc","-O","-whole-module-optimization","-parse-as-library","-swift-version","5",
           "-package-name","BaselineBench","-target","arm64-apple-macos14.0","-module-cache-path","modules",
           "-I","lib","-I","headers/Cmlx","-I","headers/shims","-I","headers/c"]
    steps.append(flags+["-module-name","OscillaSessionKit","-emit-object","-emit-module","-emit-module-path",
                         "objects/OscillaSessionKit.swiftmodule",S["SESSION"],KIT+"PromptReader.swift",
                         "-o","objects/session.o"])
    steps.append(flags+["-module-name","oscilla","-I","objects",S["CLI"],"objects/session.o",*engine,*objects,
                        "-Xlinker","-dead_strip","-Xlinker","-rpath","-Xlinker","/usr/lib/swift",
                        "-lc++","-framework","Foundation","-framework","Accelerate","-framework","Metal","-o","oscilla"])
    steps.append(["clang++","-std=c++17","-O3","-Illama/include","-Illama/ggml/include","-Illama/vendor",
                  S["LLAMA"],"-L../build/bin","-lllama","-lggml","-lggml-base","-Wl,-rpath,"+RPATH,
                  "-o","backend_llama"])
    return steps


def inputs(pb):
    paths,ds=A["parents"](pb)
    files={}
    for k,p in paths.items():
        if k.startswith(("lib/","headers/","resources/")) and k not in ("lib/OscillaEngine.o","headers/c/OscillaEngine.h"):
            name=k.removeprefix("resources/")
            files[name]=read(p)
            require(sha(files[name])==ds[k],"pbench changed")
    core={str(p.relative_to(ROOT)):read(p) for p in (ROOT/BASE).rglob("*") if p.is_file()}
    require(len(core)==12 and sha(raw({k:sha(v) for k,v in core.items()}))==NATIVE,"engine drift")
    files.update(core)
    for k in ("OscillaEngine.h","OscillaProjectBudget.h"):
        files["headers/c/"+k]=core[BASE+"include/"+k]
    reader=KIT+"PromptReader.swift"
    files[reader]=read(ROOT/reader)
    require(sha(files[reader])==READER,"reader drift")
    overlay,meta=S["render"](ROOT)
    require(sha(raw(meta))==STAGE,"clock stage")
    files.update(overlay)
    files["stage.json"]=raw(meta)
    ll=pb/"backend/llama"
    inc={str(p.relative_to(ll)):read(p) for part in ("include","ggml/include","vendor")
         for p in (ll/part).rglob("*") if p.is_file() and p.suffix in (".h",".hpp")}
    require(len(inc)==37 and sha(raw({k:sha(v) for k,v in inc.items()}))==INCLUDES,"foreign llama headers")
    files.update({"llama/"+k:v for k,v in inc.items()})
    receipt=dict(schema=1,builder=sha(read(Path(__file__).resolve())),stage=STAGE,
                 native=NATIVE,engine_objects=list(SOURCES),reader=READER,headers=INCLUDES,pbench=A["INPUTS"],
                 files={k:sha(data) for k,data in files.items()},steps=settings(files))
    return files,receipt


def runtime_pins():
    return {"requirements.lock":R["INPUTS"]["backend/requirements.lock"],
            **{"build/"+k:v for k,v in R["INPUTS"].items() if k.startswith("bin/")}}


def backend(pb,root,create):
    require(root.resolve(strict=True)==root and ".build" in root.parts and root.is_dir() and
            root not in pb.parents and pb not in root.parents,"private backend")
    if create:
        require(not (root/"build").exists() and not (root/"venv").exists(),"new runtime required")
        (root/"venv").symlink_to(pb/"backend/venv",target_is_directory=True)
    require((root/"venv").is_symlink() and (root/"venv").resolve(strict=True)==pb/"backend/venv","wrong venv")
    for k,h in runtime_pins().items():
        orig=pb/"backend"/k
        if create:
            p=orig.resolve(strict=True)
            require(p.parent==orig.parent and sha(read(p))==h,"llama input")
            write(root/k,read(p))
        require(sha(read(root/k))==h,"runtime drift")
    require(set((root/"build/bin").iterdir())=={root/k for k in runtime_pins() if k.startswith("build/")},"library set")
    versions="""import importlib.metadata as m,sys
for s in open(sys.argv[1]):
 k,v=s.strip().split('==')
 if m.version(k)!=v: raise SystemExit('package drift')
"""
    subprocess.run([root/PY,"-I","-B","-c",versions,root/"requirements.lock"],check=True,timeout=20)
    return sha(read((root/PY).resolve(strict=True)))


def stage(pb,slot,new=False,first=False):
    require(slot.resolve()==slot and slot.is_absolute() and ".build" in slot.parent.parts and
            pb not in slot.parents and slot!=pb,"private staging folder")
    exe=backend(pb,slot.parent,first)
    files,receipt=inputs(pb)
    receipt.update(python=exe,external=runtime_pins())
    if new:
        slot.mkdir(mode=0o700)
        for k,data in files.items():
            write(slot/k,data)
        write(slot/"inputs.json",raw(receipt))
    require(read(slot/"inputs.json")==raw(receipt),"receipt")
    for k,h in receipt["files"].items():
        require(sha(read(slot/k))==h,"different source or object")
    expected=set(files)|{"inputs.json"}
    others={str(f.relative_to(slot)) for f in slot.rglob("*") if not f.is_dir()
            and not f.relative_to(slot).parts[0] in ("objects","modules")}
    require(others-{"oscilla","backend_llama","manifest.json","linked.json"}==expected,"unexpected inputs")
    return receipt


def linkage(exe,role):
    require(exe.resolve(strict=True)==exe and os.access(exe,os.X_OK),"executable")
    def tool(opt):
        return subprocess.check_output(["otool",opt,exe],text=True,timeout=30).splitlines()
    libs=[line.strip().split(" (compatibility")[0] for line in tool("-L")[1:]]
    ld=[s.strip().split(" (offset")[0][5:] for s in tool("-l") if s.strip().startswith("path ")]
    if role=="llama":
        require(ld==[RPATH] and {x for x in libs if x.startswith("@")}==
                {"@rpath/lib"+k+".1.dylib" for k in ("llama","ggml","ggml-base")},"llama linkage")
        require(all(x.startswith(("@rpath/","/usr/lib/","/System/Library/")) for x in libs),"unregistered llama lib")
    else:
        require(ld==["/usr/lib/swift"] and
                all(x.startswith(("@rpath/libswift","/usr/lib/","/System/Library/")) for x in libs),
                "Swift linkage")
    return dict(images=sorted(libs),paths=ld)


def verify(pb,slot,link=False):
    receipt=stage(pb,slot)
    if link:
        require(all(os.environ.get(k)=="1" for k in STEPS),"queue flags")
        for k in ("objects","modules"):
            (slot/k).mkdir(mode=0o700)
        for cmd in receipt["steps"]:
            subprocess.run(cmd,cwd=slot,check=True,timeout=360)
        require(stage(pb,slot)==receipt,"input drift after link")
    exes={"original":slot/"oscilla","llama":slot/"backend_llama"}
    deps=dict(schema=1,inputs=sha(raw(receipt)),objects={p.name:sha(read(p)) for p in (slot/"objects").glob("*.o")},
              linkage={k:linkage(f,k) for k,f in exes.items()})
    require(len(deps["objects"])==7,"incomplete compilation")
    m=dict(schema=1,stage=STAGE,dependencies=sha(raw(deps)),python=receipt["python"],
           **{k:sha(read(v)) for k,v in exes.items()})
    R["check_build"](m)
    if link:
        write(slot/"linked.json",raw(deps))
        write(slot/"manifest.json",raw(m))
    require(read(slot/"linked.json")==raw(deps) and read(slot/"manifest.json")==raw(m),"unverified build")
    return sha(raw(m))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("sources","first","restage","link","check"))
    ap.add_argument("--pbench",type=Path,required=True)
    ap.add_argument("--slot",type=Path)
    args=ap.parse_args()
    os.umask(0o077)
    pb=args.pbench.resolve(strict=True)
    if args.action=="sources":
        print(sha(raw(inputs(pb)[1])))
    elif args.action in ("first","restage"):
        print(sha(raw(stage(pb,args.slot,True,args.action=="first"))))
    else:
        print(verify(pb,args.slot,args.action=="link"))


if __name__=="__main__":
    main()
