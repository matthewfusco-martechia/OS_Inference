"""Private CPU-only Swift importer and grant handshake. No device or session kit."""
from hashlib import sha256
from pathlib import Path
import json
import runpy
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
CHECK=HERE.parent/"DecodeHostCheck"/"check.py"
CHECK_SHA="b962ec2e2330ca695cc515c3fd535bb3326a4f71f36b42d2a479ca564af9e59c"
RENDER="ae638c4cbc8a5bd5b0e660e792750f4191dd539aa2d8c57effd85b71cc0a29db"
DERIVED="d99283ae9f6d9f555562a7a9756c145ca079d0ae9f42f7cb3d0143b9d67ae229"
LOCAL="c0c2428326bdd168c21f9fd9fd3d2d60ef02353e586105848a66879528791363"
SESSION="Research/ProjectSession/"
HOST=["LiveInbox.swift","InteractiveProducer.swift","DynamicDecode.swift","WarmTrace.swift","VetoControl.swift"]
FLAGS=["OS_PROJECT_LIVE","OS_PROJECT_DYNAMIC","OS_PROJECT_INTERACTIVE","OS_PROJECT_RELIABLE",
       "OS_PROJECT_COMBINED","OS_PROJECT_WARM","OS_PROJECT_VETO"]


def require(ok):
    if not ok: raise ValueError("unrecognized CPU probe configuration")


def prior():
    require(CHECK.resolve(strict=True)==CHECK and sha256(CHECK.read_bytes()).hexdigest()==CHECK_SHA)
    return runpy.run_path(str(CHECK))


def extract(prev,t):
    files=prev["sources"](t)
    doubles=prev["harness"]()
    src=doubles["fake.cpp"]
    anchor=b"\nstruct Session {"
    require(src.count(anchor)==1)
    files.update({"abi.h":doubles["abi.h"],"cpu.inc":src.split(anchor)[0]})
    for name in HOST: files[name]=t[SESSION+name]
    sink=t["Apps/BaselineBench/Sources/OscillaSessionKit/Oscilla.swift"]
    require(sink.count(b"final class TokenSink {")==1)
    first=sink.index(b"final class TokenSink {")
    alias=b"typealias Evidence = [String: Any]"
    require(t[SESSION+"LiveContract.swift"].count(alias)==1)
    files["Leaf.swift"]=sink[first:sink.index(b"\n}",first)+2]+b"\n"+alias+b"\n"
    require(prev["digest"](files)==DERIVED)
    return files


def validate(runs):
    expected=[dict(ordinal=k,cases=54,outer_commits=30,chat_commits=21,
                   substitutions_blocked_by_test=6) for k in (8,16)]
    require(json.dumps(runs,sort_keys=True)==json.dumps(expected,sort_keys=True))


def main():
    prev=prior()
    m=prev["authenticated"]()
    require(m["OUT"]==RENDER)
    native=extract(prev,m["render"]())
    local={n:(HERE/n).read_bytes() for n in ["Bridge.h","Bridge.cpp","Trial.swift","Layout.swift"]}
    require(prev["digest"](local)==LOCAL)
    with tempfile.TemporaryDirectory(dir=HERE,prefix="offline-") as scratch:
        for name,data in {**native,**local}.items():
            (Path(scratch)/name).write_bytes(data)
        root=dict(PATH="/usr/bin:/bin",HOME=scratch,TMPDIR=scratch,CLANG_MODULE_CACHE_PATH=scratch+"/modules")
        def call(*args,flags=None):
            r=subprocess.run(args,cwd=scratch,check=True,timeout=60,text=True,stdout=subprocess.PIPE,
                             env={**root,**(flags or {})})
            return r.stdout
        macros=["-D"+k for k in FLAGS]
        call("/usr/bin/c++","-std=c++17","-I.","-O0","-Wall","-Wextra","-Werror",
             *macros,"-c","Bridge.cpp","-o","Bridge.o")
        call("/usr/bin/swiftc","-swift-version","5","-parse-as-library","-Onone",
             "-module-cache-path",scratch+"/modules","-module-name","SyntheticContinuation",
             "-import-objc-header","Bridge.h","-I.",*macros,
             *(arg for macro in macros for arg in ("-Xcc",macro)),
             "Bridge.o","-lc++","Leaf.swift",*HOST,"Layout.swift","Trial.swift","-o","cpu")
        flags=dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING="one",OS_PROJECT_COMBINED_ACK="1",
                   OS_PROJECT_VETO="retained",OS_PROJECT_RESUME_LAYER="1")
        runs=[json.loads(call("./cpu","synthetic","32704","interactive","cpu","decode",str(k),
                             flags=flags)) for k in (8,16)]
    validate(runs)
    return dict(render=RENDER,derived=prev["digest"](native),local=prev["digest"](local),runs=runs,
                device=False,admission=False)


if __name__=="__main__":
    print(json.dumps(main(),sort_keys=True,indent=2))
