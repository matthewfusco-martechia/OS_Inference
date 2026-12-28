"""Extract a small compile-only iOS record from an isolated successful Release build."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess

OBJECTS = ("OscillaEngine.o","OscillaKernels.o","OscillaSessionKit.o")
MODULE = "OscillaSessionKit.swiftmodule/arm64-apple-ios.swiftmodule"
SUCCESS = "Release, generic iOS compile only, success"
RULE = dict(scheme="OscillaSessionKit",platform="IOS",configuration="Release",architecture="arm64",
            signing=False,deployed=False,execution=False)
HEX = re.compile("[a-f0-9]{64}")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def shell(*cmd):
    return subprocess.run(cmd,check=True,capture_output=True,text=True).stdout.strip()


def identity(f):
    data = f.read_bytes()
    check(f.is_file() and not f.is_symlink() and len(data)>1024,"missing or invalid artifact")
    return dict(bytes=len(data),sha256=sha256(data).hexdigest())


def metadata(source):
    found = {}
    for name in ("platform","minos","sdk"):
        fields = re.findall(r"(?m)^\s*"+name+r"\s+(\S+)\s*$",source)
        check(len(fields)==1,"expected one "+name)
        found[name] = fields[0]
    check(found["platform"]=="IOS","not a physical iOS target")
    return found


def warnings(log):
    check(log.splitlines()[-1]==SUCCESS and ": error:" not in log,"incomplete compile log")
    records = [r for r in log.splitlines() if ": warning:" in r]
    categories = {"dependency_cpp17":0,"metal_context_pointer":0,"other":0}
    for line in records:
        if "/checkouts/mlx-swift/" in line and "-Wc++17-extensions" in line:
            categories["dependency_cpp17"] += 1
        elif "/MetalContext.swift:" in line and "UnsafeRawPointer" in line:
            categories["metal_context_pointer"] += 1
        else:
            categories["other"] += 1
    return categories


def capture(root,logfile):
    run = lambda *args:shell("git","-C",str(root),*args)
    check(not run("status","--porcelain"),"use a clean build worktree")
    folder = root/"Apps/BaselineBench/.build/xcode/Build/Products/Release-iphoneos"
    log = logfile.read_bytes()
    version = shell("xcodebuild","-version").splitlines()
    check(len(version)==2,"version")
    artifacts = {MODULE:identity(folder/MODULE)}
    for name in OBJECTS:
        path = folder/name
        check(shell("lipo","-archs",str(path))=="arm64","wrong architecture")
        artifacts[name] = dict(**identity(path),**metadata(shell("xcrun","vtool","-show-build",str(path))))
    return dict(schema=1,revision=run("rev-parse","HEAD"),compiler=version,settings=RULE,
                artifacts=artifacts,diagnostics=warnings(log.decode()),log_sha256=sha256(log).hexdigest())


def replay(data):
    check(set(data)=={"schema","revision","compiler","settings","artifacts","diagnostics","log_sha256"} and
          data["schema"]==1 and re.fullmatch("[a-f0-9]{40}",data["revision"]) and
          HEX.fullmatch(data["log_sha256"]) and data["settings"]==RULE,"unexpected compile scope")
    v,build = data["compiler"]
    check(re.fullmatch(r"Xcode [0-9.]+",v) and re.fullmatch("Build version [a-zA-Z0-9]+",build),"compiler")
    diag = data["diagnostics"]
    check(set(diag)=={"dependency_cpp17","metal_context_pointer","other"} and
          all(type(t) is int and t>=0 for t in diag.values()),"warning count")
    a = data["artifacts"]
    check(set(a)==set(OBJECTS)|{MODULE} and len({i["sha256"] for i in a.values()})==4,"build outputs")
    for name,meta in a.items():
        check(HEX.fullmatch(meta["sha256"]) and type(meta["bytes"]) is int and meta["bytes"]>1024,"digest")
        allowed = {"bytes","sha256"}
        if name!=MODULE:
            allowed |= {"platform","minos","sdk"}
            check(meta["platform"]=="IOS" and all(re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,2}",meta[k])
                  for k in ("minos","sdk")),"iOS platform")
        check(set(meta)==allowed,"unexpected fields")
    check(len({(a[k]["minos"],a[k]["sdk"]) for k in OBJECTS})==1,"mixed SDKs")
    return dict(warnings=sum(diag.values()),sdk=a[OBJECTS[0]]["sdk"],minimum=a[OBJECTS[0]]["minos"])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--tree",type=Path)
    p.add_argument("--log",type=Path)
    args = p.parse_args()
    if args.tree:
        record = capture(args.tree,args.log)
        replay(record)
        with args.output.open("x") as f:
            print(json.dumps(record,sort_keys=True,indent=2),file=f)
    print(replay(json.loads(args.output.read_bytes())),sha256(args.output.read_bytes()).hexdigest())
