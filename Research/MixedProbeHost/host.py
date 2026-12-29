"""Offline composition and separately supervised build. No inference entry point."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import pwd
import re
import runpy
import shutil
import stat
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERIFY = "ba99590693526a99792a67f312bbc3af67568412fe12a39cf27a1c30b16a620b"
COMMAND_PIN = "ce14e8efc425cfac7872e3283b70a4cb814c4ce4e4f635b1a8f2f5b60ba75477"
RELEASE = "f3ca968e2cc2ba4a29bf74b7bbef517c19f3d0f2971be7edc0f065ab4840eaf6"
PACKAGE = "817ce4b7c85deb7ba149aebac1d50ca2184ac5985d2ce96b5b7ecedf54013e29"
K32 = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
EXE = "mixed-probe"
COMMAND = "Apps/BaselineBench/Sources/oscilla/Command.swift"
NATIVE = ("Engine.cpp", "PromptProjection.cpp", "Checkpoint.mm", "Metal/MetalBackend.mm")
NATIVE_OBJ = tuple("objects/"+Path(name).name+".o" for name in NATIVE)
DEPS = ("Cmlx ComplexModule Crypto EventSource Hub HuggingFace InternalCollectionsUtilities Jinja "
        "MLX MLXLLM MLXLMCommon MLXNN MLXOptimizers Numerics OrderedCollections OscillaKernels "
        "RealModule Tokenizers _NumericsShims yyjson").split()
MODULES = tuple(name+".swiftmodule/arm64-apple-macos.swiftmodule" for name in DEPS
                if name not in {"Cmlx","_NumericsShims","yyjson"})
BUNDLES = ("mlx-swift_Cmlx.bundle", "swift-crypto_Crypto.bundle", "swift-transformers_Hub.bundle")
HEADERS = ("yyjson/src/yyjson.h", "swift-numerics/Sources/_NumericsShims/include/_NumericsShims.h")
MODEL = "Developer/oscilla-models/Qwen3-14B-4bit-128K"
FRAME = ("config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json "
         "merges.txt vocab.json model.safetensors.index.json model-00001-of-00002.safetensors "
         "model-00002-of-00002.safetensors").split()
MAP = b'''module OscillaEngine {header "../../Sources/OscillaEngine/include/OscillaEngine.h" export *}
module yyjson {header "yyjson.h" export *}
module _NumericsShims {header "_NumericsShims.h" export *}
'''
CAP = 65536


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n").encode()


def sha(data):
    return sha256(data).hexdigest()


def pin(obj):
    return sha(encode(obj))


def valid(value):
    return type(value) is str and value != "0"*64 and bool(re.fullmatch("[0-9a-f]{64}",value))


def clean(path):
    p = Path(os.path.abspath(path))
    require(p == p.resolve(), "symlink or redirected path")
    return p


def stamp(st):
    require(stat.S_ISREG(st.st_mode) and st.st_size > 0, "empty or nonregular input")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def inspect_files(paths, dest=None):
    """Hold descriptors through path revalidation. Optionally copy the hashed bytes."""
    with ExitStack() as stack:
        opened, hashes = {}, {}
        for k, p in paths.items():
            p = clean(p)
            require(p.is_file(), "missing inventory file")
            fd = os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
            f = stack.enter_context(os.fdopen(fd,"rb"))
            opened[k] = (p,f,stamp(os.fstat(fd)))
        for k, (_,f,_) in opened.items():
            h = sha256()
            with ExitStack() as writes:
                if dest:
                    d = dest(k)
                    d.parent.mkdir(parents=True,exist_ok=True)
                    out = writes.enter_context(d.open("xb"))
                while block := f.read(1<<20):
                    h.update(block)
                    if dest:
                        out.write(block)
            hashes[k] = h.hexdigest()
        for p,f,initial in opened.values():
            require(stamp(os.fstat(f.fileno())) == initial == stamp(clean(p).lstat()), "changed input")
        return hashes


def pinned(path, expected):
    path = clean(path)
    require(path.is_file() and sha(path.read_bytes()) == expected, "source pin mismatch")
    return path


V = runpy.run_path(str(pinned(HERE.parent/"MixedWriteProof/verify.py",VERIFY)))
A = V["P"]["A"]
R = A["R"]
PLAN = R["read"](R["EVIDENCE"]/"k32-02/data/plan.json",K32)
OBJECTS = dict(zip((n+".o" for n in DEPS),PLAN["objects"],strict=True))
INPUTS = PLAN["inputs"]
PROMPTS = {n:x["score"]["prompt"] for n,x in A["anchors"]().items()}
require(len(OBJECTS)==20 and len(MODULES)==17 and
        pin(dict(stage=PLAN["stage"]["k32"],objects=OBJECTS))==PLAN["build_inputs"]["k32"],
        "K32 object order mismatch")
require(len(PROMPTS)==len(set(PROMPTS.values()))==5 and
        set(INPUTS)==set(FRAME) and PLAN["checkpoint"]==A["CHECKPOINT"]==
        sha(b"".join((32).to_bytes(4,"big")+bytes.fromhex(INPUTS[k]) for k in FRAME)),
        "input registry mismatch")


def sources():
    files = V["S"]["sources"]()
    V["audit_sources"](files)
    require(len(files)==12 and COMMAND not in files, "wrong support set")
    template = pinned(HERE/"Command.swift.in",COMMAND_PIN).read_text()
    for key, items in (("@PROMPTS@",PROMPTS),("@MODEL@",INPUTS)):
        text = "\n".join('        "' + k + '": "' + h + '",' for k,h in sorted(items.items()))
        require(template.count(key)==1, "template shape")
        template = template.replace(key,text)
    files[COMMAND] = template.replace("@CHECKPOINT@",A["CHECKPOINT"]).encode()
    return files


def commands():
    """All paths are relative to the new private slot. Use only the verified inputs."""
    core = "Sources/OscillaEngine/"
    target = ["-target","arm64-apple-macos14.0"]
    calls = []
    for src,obj in zip(NATIVE,NATIVE_OBJ,strict=True):
        opts = ["-fobjc-arc"] if src.endswith(".mm") else []
        calls.append(["/usr/bin/clang++",*target,"-O3","-std=c++17","-DNDEBUG","-I"+core+"include",
                      "-fvisibility=hidden",*opts,"-c",core+src,"-o",obj])
    calls.append(["/usr/bin/swiftc",*target,"-parse-as-library","-swift-version","5","-O",
                  "-whole-module-optimization","-package-name","BaselineBench","-module-name","MixedProbeHost",
                  "-module-cache-path","work/cache","-I","work/modules","-I","work/headers",
                  "-Xcc","-Iwork/cmlx",V["S"]["SESSION"],V["S"]["READER"],COMMAND,
                  *NATIVE_OBJ,*("work/objects/"+n for n in OBJECTS),"-Xlinker","-dead_strip",
                  "-Xlinker","-rpath","-Xlinker","/usr/lib/swift","-lc++","-framework","Foundation",
                  "-framework","Metal","-framework","Accelerate","-o",EXE])
    return calls


def manifest():
    pinned(ROOT/"Apps/BaselineBench/Package.resolved",PACKAGE)
    return dict(schema=1, role="mixed-write-audit", host=sha(Path(__file__).read_bytes()),
                command=COMMAND_PIN, parent=V["RECEIPT"], verifier=VERIFY, package=PACKAGE,
                files={k:sha(v) for k,v in sources().items()}, modulemap=sha(MAP),
                order=V["ORDER"], cases=list(PROMPTS), prompts=PROMPTS, inputs=INPUTS,
                checkpoint=A["CHECKPOINT"], k32_plan=K32, objects=OBJECTS, commands=commands(), release=RELEASE,
                stdout_limit=CAP, launch_allowed=False)


def tree(path):
    root = clean(path)
    require(root.is_dir(), "missing inventory directory")
    out = {}
    for p in sorted(root.rglob("*")):
        name = p.relative_to(root).as_posix()
        require(not p.is_symlink() and (p.is_dir() or p.is_file()), "unsafe inventory entry")
        require(re.fullmatch(r"[\w./+\-]+",name,re.ASCII), "unsafe inventory name")
        if p.is_file():
            out[name] = p
    return out


def dependency_paths(xcode):
    x = clean(xcode)
    lib = x/"Build/Products/Release"
    dep = x/"SourcePackages/checkouts"
    paths = {f"objects/{k}":lib/k for k in OBJECTS}
    paths.update({f"modules/{k}":lib/k for k in MODULES})
    paths.update({"headers/"+Path(k).name:dep/k for k in HEADERS})
    paths.update({"cmlx/"+k:p for k,p in tree(dep/"mlx-swift/Source/Cmlx/include").items()})
    for b in BUNDLES:
        paths.update({f"{b}/{k}":p for k,p in tree(lib/b).items()})
    return paths


def validate_inventory(data, inventory_pin):
    require(valid(inventory_pin), "missing inventory pin")
    require(type(data) is dict and set(data)=={"schema","role","package","files"} and
            type(data["schema"]) is int and data["schema"]==1 and data["role"]=="project-release-k32" and
            data["package"]==PACKAGE and type(data["files"]) is dict, "wrong inventory shape")
    files=data["files"]
    fixed = {"objects/"+k:v for k,v in OBJECTS.items()}
    names=set(fixed)|{"modules/"+m for m in MODULES}|{"headers/"+Path(h).name for h in HEADERS}
    require(names<=files.keys(), "missing object, module or header")
    require(all(files[k]==v for k,v in fixed.items()), "wrong K32 Release object")
    roots=("cmlx/",)+tuple(k+"/" for k in BUNDLES)
    for k,v in files.items():
        require(type(k) is str and valid(v) and re.fullmatch(r"[\w./+\-]+",k,re.ASCII) and
                not set(k.split("/")) & {"",".",".."} and (k in names or k.startswith(roots)),
                "wrong inventory entry")
    require("cmlx/module.modulemap" in files and any(k.startswith("cmlx/") and k.endswith(".h") for k in files)
            and all(any(k.startswith(b+"/") and k.endswith("/Info.plist") for k in files) for b in BUNDLES)
            and any(k.startswith(BUNDLES[0]+"/") and k.endswith(".metallib") for k in files),
            "missing Cmlx interface or resource bundle")
    require(pin(data)==inventory_pin, "module or bundle inventory drift")
    return data


def inventory(xcode):
    hashes=inspect_files(dependency_paths(xcode))
    doc=dict(schema=1,role="project-release-k32",package=PACKAGE,files=hashes)
    return validate_inventory(doc,pin(doc))


def require_release(inventory_pin):
    require(valid(inventory_pin), "missing inventory pin")
    require(inventory_pin==RELEASE, "unapproved project-release inventory")


def checkpoint_bindings(model, home):
    """Only checkpoint entries may alias account-owned, regular registered files."""
    root=clean(model)
    home=clean(home)
    require(root==home/MODEL and root.is_dir(), "checkpoint role")
    directory=root.stat()
    require(directory.st_uid==os.geteuid() and not directory.st_mode & 0o022, "unsafe root")
    require({p.name for p in root.iterdir()}-{"README.md"}==set(FRAME), "checkpoint inventory")
    keys=set()
    physical={}
    entries={}
    for role in FRAME:
        slot=root/role
        origin=slot.lstat()
        require(origin.st_uid==os.geteuid() and
                (stat.S_ISREG(origin.st_mode) or stat.S_ISLNK(origin.st_mode)), "unsafe slot")
        target=slot.resolve(strict=True)
        require(target.is_relative_to(home) and slot.samefile(target), "external target")
        actual=target.lstat()
        identity=(actual.st_dev,actual.st_ino)
        require(actual.st_uid==os.geteuid() and not actual.st_mode & 0o022 and identity not in keys,
                "unsafe or duplicate target")
        keys.add(identity)
        physical[role]=target
        entries[role]=[origin.st_dev,origin.st_ino,origin.st_mode,origin.st_ctime_ns,
                       sha(os.fsencode(target.relative_to(home))),stamp(actual)]
    return physical,pin(dict(root=[directory.st_dev,directory.st_ino,directory.st_ctime_ns],entries=entries))


def verify_inputs(name,fixture,model):
    """Supervisor only. Call before and after each fresh process."""
    home = pwd.getpwuid(os.geteuid()).pw_dir
    require(name in PROMPTS and os.environ.get("HOME")==home and clean(model)==Path(home)/MODEL,
            "wrong case or checkpoint role")
    path = clean(fixture)
    require(path.is_file() and 0<path.stat().st_size<=1<<20, "missing fixture or wrong size")
    targets,inventory=checkpoint_bindings(model,home)
    hashes = inspect_files({"fixture":path,**targets})
    require(hashes=={"fixture":PROMPTS[name],**INPUTS}, "fixture, tokenizer or checkpoint drift")
    require(checkpoint_bindings(model,home)==(targets,inventory), "checkpoint alias changed")
    return dict(case=name,prompt_sha256=PROMPTS[name],checkpoint=A["CHECKPOINT"],
                files=hashes,inventory=inventory)


def parse_reply(name,profile,observe,stdout):
    """Return the private record after one-job checks. Chain all arms through V.validate separately."""
    require(name in PROMPTS and type(observe) is int and (profile,observe) in V["ORDER"], "bad arm")
    require(type(stdout) is bytes and 0<len(stdout)<=CAP and stdout.count(b"\n")==1 and
            stdout.endswith(b"\n"), "private reply framing")
    try:
        doc=json.loads(stdout)
        require(encode(doc)==stdout and type(doc) is dict and set(doc)=={"counts","writes","state","ids"},
                "noncanonical private reply")
        require(encode(doc["writes"])==encode(V["required"](profile,observe)), "write witness")
        record=V["P"]["_result"]({k:doc[k] for k in ("counts","state","ids")},profile,observe)
        A["_validate"](profile,record,A["anchors"]()[name])
        return doc
    except (ValueError,KeyError,TypeError,AttributeError,IndexError,RecursionError,OverflowError):
        raise ValueError("invalid private reply") from None


def validate_build(receipt, inventory_pin, build_pin):
    """Portable receipt check under two independently recorded external pins."""
    require_release(inventory_pin)
    require(valid(build_pin), "missing build pin")
    require(type(receipt) is dict and set(receipt)=={
        "schema","inventory","source","native","binary","exe","rechecked","launch_allowed"
    } and type(receipt["schema"]) is int and receipt["schema"]==1 and
            receipt["source"]==pin(manifest()) and receipt["exe"]==EXE and
            receipt["rechecked"] is True and receipt["launch_allowed"] is False,
            "wrong build or reader")
    validate_inventory(receipt["inventory"],inventory_pin)
    native=receipt["native"]
    require(type(native) is dict and set(native)==set(NATIVE_OBJ) and
            all(map(valid,native.values())) and valid(receipt["binary"]) and
            len(set(native.values())|{receipt["binary"]})==5 and
            set(OBJECTS.values()).isdisjoint(set(native.values())|{receipt["binary"]}),
            "wrong object or binary shape")
    require(pin(receipt)==build_pin, "build pin mismatch")
    return receipt


def macho(path,kind):
    """Thin little-endian arm64 Mach-O, MH_OBJECT or MH_EXECUTE."""
    path=clean(path)
    require(path.is_file(), "missing output")
    with path.open("rb") as f:
        h=f.read(32)
    require(len(h)==32 and struct.unpack_from("<II4xI",h)==(0xfeedfacf,0x0100000c,kind),
            "wrong Mach-O shape")
    if kind==2:
        require(os.access(path,os.X_OK), "missing executable permission")


def check(xcode,slot,inventory_pin,build_pin):
    d=clean(slot)
    require(d.is_dir() and d.stat().st_uid==os.geteuid() and not d.stat().st_mode & 0o077,
            "private slot required")
    path=clean(d/"build.json")
    require(path.is_file() and path.stat().st_size<=2<<20, "missing or oversized receipt")
    pinned(path,build_pin)
    doc=validate_build(json.loads(path.read_bytes()),inventory_pin,build_pin)
    require(inventory(xcode)==doc["inventory"], "Release dependencies changed")
    m=manifest()
    bundles={k:v for k,v in doc["inventory"]["files"].items() if k.split("/")[0] in BUNDLES}
    wanted={**m["files"],**bundles,**doc["native"],"stage.json":doc["source"],
            "build.json":build_pin,EXE:doc["binary"]}
    paths=tree(d)
    require(set(paths)==set(wanted) and not (d/"work").exists(), "unexpected slot contents")
    require(inspect_files(paths)==wanted, "assembled file changed")
    for f in NATIVE_OBJ:
        macho(d/f,1)
    macho(d/EXE,2)
    return doc


def build(xcode,slot,inventory_pin,source_pin):
    """For the external coordinator after review. No package resolution or device execution."""
    m=manifest()
    require(pin(m)==source_pin, "source pin mismatch")
    require_release(inventory_pin)
    require(sys.platform=="darwin" and platform.machine()=="arm64" and all(
        os.environ.get(k)=="1" for k in ("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")),
        "supervised arm64 build required")
    dep=validate_inventory(inventory(xcode),inventory_pin)
    d=clean(slot)
    require(d.parent.is_dir() and not d.exists() and not d.is_relative_to(clean(xcode)),
            "new private slot outside Release required")
    d.mkdir(mode=0o700)
    work=d/"work"
    for k in ("objects","work/cache","work/tmp","work/home"):
        (d/k).mkdir(parents=True)

    def dest(name):
        return (d if name.split("/")[0] in BUNDLES else work)/name

    original=inspect_files(dependency_paths(xcode),dest)
    require(original==dep["files"]==inspect_files({k:dest(k) for k in original}),
            "Release inputs changed during isolation")
    files=sources()
    require({k:sha(v) for k,v in files.items()}==m["files"], "changed source before assembly")
    for k,raw in {**files,"stage.json":encode(m),"work/headers/module.modulemap":MAP}.items():
        path=d/k
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    env=dict(HOME=str(work/"home"),TMPDIR=str(work/"tmp"),LANG="C",
             PATH="/usr/bin:/bin:/usr/sbin:/sbin",CLANG_MODULE_CACHE_PATH=str(work/"cache"))
    for i,job in enumerate(commands()):
        result=subprocess.run(job,cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
        require(result.returncode==0, "compiler failure step "+str(i+1))
    require(inspect_files({k:dest(k) for k in original})==original and inventory(xcode)==dep and
            sha((work/"headers/module.modulemap").read_bytes())==m["modulemap"],
            "input drift during build")
    shutil.rmtree(work)
    native=inspect_files({k:d/k for k in NATIVE_OBJ})
    binary=inspect_files({EXE:d/EXE})[EXE]
    delivery=dict(schema=1,inventory=dep,source=source_pin,native=native,binary=binary,
                  exe=EXE,rechecked=True,launch_allowed=False)
    with (d/"build.json").open("xb") as f:
        f.write(encode(delivery))
    return check(xcode,d,inventory_pin,pin(delivery))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    sub.add_parser("sources")
    for mode in ("inventory","build","check"):
        arg=sub.add_parser(mode)
        arg.add_argument("--xcode",type=Path,required=True)
        if mode!="inventory":
            arg.add_argument("--slot",type=Path,required=True)
            arg.add_argument("--inventory-pin",required=True)
            arg.add_argument("--source-pin" if mode=="build" else "--build-pin",required=True)
    a=parser.parse_args()
    if a.mode=="sources":
        record=manifest()
    elif a.mode=="inventory":
        record=inventory(a.xcode)
    elif a.mode=="build":
        record=build(a.xcode,a.slot,a.inventory_pin,a.source_pin)
    else:
        record=check(a.xcode,a.slot,a.inventory_pin,a.build_pin)
    sys.stdout.buffer.write(encode(record))


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,TypeError,KeyError) as e:
        reason = str(e) if type(e) is ValueError else "missing or malformed input"
        raise SystemExit("Mixed host refused. "+reason) from None
