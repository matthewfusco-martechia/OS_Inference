"""Compose two frozen source maps. Build and identity run under the coordinator only."""
from hashlib import sha256
from pathlib import Path
import os
import re
import runpy
import subprocess
import time

HERE=Path(__file__).resolve().parent
READY=HERE.parent/"ProjectFirstTurnReady/review.py"
REVIEW="f7ed92c2d7a8e1670c345cbe09f9051baebf572e398bdb09dbdb7dbdeced4a2e"
if READY.resolve()!=READY or sha256(READY.read_bytes()).hexdigest()!=REVIEW:
    raise ValueError("first-turn review drift")
Q=runpy.run_path(str(READY))
D,A=Q["D"],Q["A"]
R,T,P,S=D["R"],D["T"],A["P"],A["S"]
# stage.py has verified the entire pilot helper before evaluation.
D["load"]("ProjectTurnCommitTrial/pilot.py")
L=runpy.run_path(str(HERE.parent/"ProjectTurnCommitTrial/pilot.py"))
check,sha,same,enc=A["check"],A["sha"],A["same"],A["enc"]
digest=R["digest"]
EXE="ready-probe"
RELEASE=[name for name in R["RELEASE"] if name!="Cmlx.o"]
EDITED={"device":T.DEVICE,"quantized":D["QUANT"]}
STAGE=D["STAGE"]


def valid_hash(value):
    return type(value) is str and bool(re.fullmatch("[0-9a-f]{64}",value)) and value!="0"*64


def dry():
    swift,cpp,info=D["sources"]()
    check(len(swift)==17 and len(cpp)==1667 and info["source"]==STAGE,
          "source count or digest")
    check(len(RELEASE)==20 and len(set(RELEASE))==20 and
          not {"OscillaEngine.o","Cmlx.o"}&set(RELEASE),"duplicate library")
    return dict(info,replaced=["Cmlx.o","OscillaEngine.o"],original_objects=len(RELEASE),
                source_units={k:sha(cpp[v]) for k,v in EDITED.items()})


def validate(build):
    keys={"stage","inputs","binary","native","cmlx","count","units","listing"}
    check(type(build) is dict and set(build)==keys and build["stage"]==STAGE and
          build["inputs"]==S["INPUTS_PIN"] and type(build["count"]) is int and
          build["count"]==195 and type(build["native"]) is dict and
          set(build["native"])==set(R["OBJECTS"]) and type(build["units"]) is dict and
          set(build["units"])==set(EDITED),"build inventory")
    vals=[build["binary"],build["cmlx"],build["listing"],
          *build["units"].values(),*build["native"].values()]
    check(all(map(valid_hash,vals)) and len(vals)==len(set(vals)) and
          S["STOCK_PIN"] not in vals and
          "7d8320293aa2e003cb7806a0cfa6df6cf7df5a7b39a458260a737b8e3dc868d1" not in vals,
          "build identities")
    return build


def files():
    original=R["release"]()
    native,package,meta=D["sources"]()
    check(meta["source"]==STAGE and native==D["host"](original),"host drift")
    return native,package


def unit_objects(reader,objects):
    """A same-named common or CPU object is insufficient evidence."""
    found={}
    for name,unit in EDITED.items():
        modern=reader/"build"/T.SWIFTBUILD
        if objects[0].parent==modern:
            mark=str(reader/"package"/unit).replace(" ","\\ ")
            matches=[o for o in objects if any(line.strip().removesuffix(" \\")==mark
                      for line in o.with_suffix(".d").read_text().splitlines())]
            check(len(matches)==1 and re.fullmatch(name+r"-[0-9a-f]{32}\.o",matches[0].name),
                  "edited Metal translation unit")
        else:
            matches=[o for o in objects if o.as_posix().endswith("/metal/"+name+".cpp.o")]
            check(len(matches)==1,"classic Metal object")
        found[name]=digest(matches[0])
    return found


def listing(objects):
    check(objects and all("\n" not in str(o) and "," not in str(o) for o in objects),"link paths")
    return "".join(str(o)+"\n" for o in objects).encode()


def identity(reader):
    check(reader.resolve()==reader,"reader root")
    native,package=files()
    for base,items in ((reader,native),(reader/"package",package)):
        for k,raw in items.items():
            p=base/k
            check(p.resolve()==p and p.is_file() and p.read_bytes()==raw,"changed source")
        tree=base/("src" if base==reader else "Source")
        check({p.relative_to(base).as_posix() for p in tree.rglob("*")
               if p.is_symlink() or not p.is_dir()}==
              {k for k in items if k.startswith(tree.name+"/")},"unexpected source")
    for k,path in R["LINKS"].items():
        p=reader/k
        check(p.is_symlink() and p.parent.resolve()==p.parent and
              p.resolve(strict=True)==path.resolve(strict=True),"release link")
    for folder,expected in (("headers",{Path(k).name for k in [*native,*R["LINKS"]]
                                        if k.startswith("headers/")}),
                            ("objects",set(R["OBJECTS"]))):
        check({p.name for p in (reader/folder).iterdir()}==expected,"header or object inventory")
    # SwiftPM may produce ignored administrative files only in its build and scratch roots.
    top={Path(k).parts[0] for k in [*native,*R["LINKS"]]}|{"package","objects","objects.txt",EXE}
    actual={p.name for p in reader.iterdir()}
    check(top<=actual and actual-top<={"build","modules","cache","config","security","tmp"} and
          all((reader/p).is_dir() and (reader/p).resolve()==reader/p for p in actual-top),
          "unexpected reader artifacts")
    objects,merged=T.objects(reader)
    units=unit_objects(reader,objects)
    link=reader/"objects.txt"
    check(T.regular(link) and link.read_bytes()==listing(objects),"object listing changed")
    exe=reader/EXE
    check(T.regular(exe) and os.access(exe,os.X_OK) and
          all(T.regular(reader/"objects"/o) for o in R["OBJECTS"]),"missing product")
    return validate(dict(stage=STAGE,inputs=S["INPUTS_PIN"],binary=digest(exe),
             native={k:digest(reader/"objects"/k) for k in R["OBJECTS"]},units=units,
             count=len(objects),cmlx=merged,listing=sha(enc([
                o.relative_to(reader/"build").as_posix() for o in objects]))))


def build(reader,guard):
    """New output tree only. No original dependency is written or relinked."""
    guard()
    native,package=files()
    reader.mkdir(mode=0o700)
    T.put(reader,native)
    T.put(reader/"package",package)
    for name,path in R["LINKS"].items():
        (reader/name).symlink_to(path)
    for name in ("objects","tmp","modules"):
        (reader/name).mkdir(mode=0o700)
    env={k:os.environ[k] for k in ("HOME","PATH","LANG","DEVELOPER_DIR") if k in os.environ}
    env.update(TMPDIR=str(reader/"tmp"),CLANG_MODULE_CACHE_PATH=str(reader/"modules"),
               SWIFTPM_MODULECACHE_OVERRIDE=str(reader/"modules"))
    def run(command,seconds):
        guard()
        start=time.monotonic()
        proc=subprocess.Popen(command,cwd=reader,env=env,stdin=subprocess.DEVNULL,start_new_session=True)
        try:
            R["POWER"].collect(proc,ready=lambda:time.monotonic()-start<seconds and
                               R["POWER"].powered(),label="first-turn diagnostic build")
        finally:
            L["cleanup"](proc)
        guard()
    run(["/usr/bin/swift","build","--package-path",reader/"package","--scratch-path",reader/"build",
         "--cache-path",reader/"cache","--config-path",reader/"config","--security-path",reader/"security",
         "--configuration","release","--target","Cmlx","--jobs","4","-Xcxx","-DNDEBUG"],1800)
    obj,cmlx=T.objects(reader)
    unit_objects(reader,obj)
    response=reader/"objects.txt"
    check("," not in str(response) and "\n" not in str(response),"response file")
    T.F.exclusive(response,listing(obj))
    for source,out in zip(R["NATIVE"],R["OBJECTS"]):
        arc=["-fobjc-arc","-fblocks"] if source.endswith(".mm") else []
        run(["/usr/bin/clang++",*R["TARGET"],"-std=c++17","-DNDEBUG","-O3","-fvisibility=hidden",
             *arc,"-I",reader/"src/include","-c",reader/"src"/source,"-o",reader/"objects"/out],120)
    run(["/usr/bin/swiftc",*R["TARGET"],"-parse-as-library","-swift-version","5","-O",
         "-whole-module-optimization","-package-name","BaselineBench","-module-name","FollowProbe",
         "-module-cache-path",reader/"modules","-I",reader/"headers","-I",S["LIB"],
         "-Xcc","-I"+str(S["CMLX"]),*(reader/k for k in native if k.endswith(".swift")),
         *(reader/"objects"/k for k in R["OBJECTS"]),*(S["LIB"]/k for k in RELEASE),
         "-Xlinker","-filelist","-Xlinker",response,"-Xlinker","-dead_strip",
         "-Xlinker","-rpath","-Xlinker","/usr/lib/swift","-lc++","-framework","Foundation",
         "-framework","Metal","-framework","Accelerate","-o",reader/EXE],240)
    final=identity(reader)
    check(final["cmlx"]==cmlx,"changed build")
    return final
