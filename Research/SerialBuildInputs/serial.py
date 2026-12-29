"""Offline identity and output checks for a new serial 14B research probe."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import stat
import struct

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "Research/BenchmarkInputs/inputs.py"
BENCH_SHA = "36e029e612ef5da49a4794f5319e93bf9beb4d6f8b4c34f77d7f86117ee04f19"
if BENCH.resolve() != BENCH or sha256(BENCH.read_bytes()).hexdigest() != BENCH_SHA:
    raise ValueError("changed_parent")
B = runpy.run_path(str(BENCH))
require = B["require"]
Inventory = B["Inventory"]
CORE = Path("Sources/OscillaEngine")
PROBE = Path("Research/ProjectSession")
KIT = Path("Apps/BaselineBench/Sources/OscillaSessionKit")
PACKAGE = Path("Apps/BaselineBench/Package.resolved")
SOURCE = "8ba2304e3a25cdcfc7897fa3e0cf1944e0cada5b468563c940e8a97cf52558b6"
RECIPE = "5e03efdc8dd99e94a7af7e8e7b1ef1e83fa1418257645aca8e98b2b68a62f086"
SWIFT = "c54866a4852181cf0d0506f0ac0399a3c0931ec36c2751a44c60ae03cfd935ae"
RESOLVED = "817ce4b7c85deb7ba149aebac1d50ca2184ac5985d2ce96b5b7ecedf54013e29"
CXX = ("Checkpoint.mm", "Engine.cpp", "ProjectBudget.cpp", "ProjectPrefix.cpp", "Metal/MetalBackend.mm")
NATIVE = tuple(Path(n).name + ".o" for n in CXX) + ("ArchiveIO.cpp.o",)
RESOURCES = ("mlx-swift_Cmlx.bundle", "swift-crypto_Crypto.bundle", "swift-transformers_Hub.bundle")
PRODUCTS = Path("Build/Products/Release")
CHECKOUT = Path("SourcePackages/checkouts")
YY = CHECKOUT / "yyjson/src/yyjson.h"
SHIM = CHECKOUT / "swift-numerics/Sources/_NumericsShims/include/_NumericsShims.h"
CMLX = CHECKOUT / "mlx-swift/Source/Cmlx/include"


def fingerprint(record):
    return sha256(json.dumps(record, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def sources(audit, root):
    """Hash the explicit serial closure. Also reject new inputs selected by build.sh globs."""
    audit.directory(root)
    units = {CORE / n for n in CXX} | {PROBE / "ArchiveIO.cpp"}
    native = {p.relative_to(root) for glob in ("*.cpp","*.mm","Metal/*.mm")
              for p in (root / CORE).glob(glob)}
    require(native == {CORE / n for n in CXX}, "compile_set")
    paths = units | {CORE / "Backend.hpp", PROBE / "ArchiveIO.h"}
    paths.update(f.relative_to(root) for glob in ("include/*.h","Metal/*.hpp") for f in (root/CORE).glob(glob))
    paths.update(KIT / (n+".swift") for n in ("PromptReader","Oscilla","ProjectPlan","ProjectReader","ProjectStorage"))
    paths.update(PROBE / (n+".swift") for n in ("ActiveAudit","CheckpointLease","AppleArchive",
                                                "IsolationContract","AdmissionContract","Probe"))
    paths.add(Path("scripts/project/build.sh"))
    raw = {p.as_posix():audit.read(root/p) for p in sorted(paths)}
    require(len(raw) == 25 and raw["scripts/project/build.sh"] == RECIPE and fingerprint(raw)==SOURCE,
            "serial_source")
    data = audit.read(root / PACKAGE,RESOLVED,document=True)
    pins = {x["identity"]:x["state"]["revision"] for x in data["pins"]}
    require(len(pins)==len(data["pins"])==12, "package_set")
    return pins


def group(audit, root, names):
    """Cover every file in a selected directory, with stable paths and no nested aliases."""
    records = {}
    for path in names:
        base = root / path
        if base.is_dir():
            audit.directory(base)
            for f in sorted(base.rglob("*")):
                if f.is_dir():
                    audit.directory(f)
                else:
                    records[f.relative_to(root).as_posix()] = audit.read(f)
        else:
            records[str(path)] = audit.read(base)
    require(records, "empty_group")
    return {"count":len(records), "sha256":fingerprint(records)}


def inputs(root, xcode, revisions):
    audit = Inventory()
    expected = sources(audit, root)
    require(revisions == expected, "different_package")
    ref = B["anchors"](audit,root/"Review")["OS_PROJECT_OBJECTS"]
    lib = audit.directory(xcode/PRODUCTS)
    B["objects"](audit,lib,ref)
    modules = sorted(PRODUCTS/(Path(n).stem+".swiftmodule") for n in ref
                     if n not in {"Cmlx.o","yyjson.o","_NumericsShims.o"})
    require(len(modules)==17 and all((xcode/n).is_dir() for n in modules), "module_count")
    require({p.name for p in lib.glob("*.bundle")} == set(RESOURCES), "extra_bundle")
    observed = dict(objects={"count":len(ref),"sha256":fingerprint(ref)},
                    modules=group(audit,xcode,modules),
                    headers=group(audit,xcode,[YY,SHIM,CMLX]),
                    resources=group(audit,xcode,[PRODUCTS/n for n in RESOURCES]))
    audit.close()
    require(observed == PINNED_ARTIFACTS, "external_inputs")
    return dict(serial_files=25, source_sha256=SOURCE, build_script_sha256=RECIPE,
                package_sha256=RESOLVED, dependencies=12, modules=17, groups=observed, can_launch=False)


def macho(audit, path, kind):
    sig = audit.read(path)
    st = path.lstat()
    require(st.st_nlink == 1 and (kind!=2 or bool(st.st_mode & stat.S_IXUSR)), "output_permissions")
    with path.open("rb") as f:
        header=f.read(32)
    require(len(header)==32, "not_mach_o")
    magic, cpu, _, actual, ncmds, cmdsize = struct.unpack_from("<IIIIII",header)
    require((magic,cpu,actual)==(0xfeedfacf,0x0100000c,kind) and 0<ncmds<=cmdsize//8 and
            32+cmdsize<=st.st_size, "mach_o_type")
    return sig


def module_map(root, xcode):
    pairs = [("OscillaEngine", root/CORE/"include/OscillaEngine.h"), ("yyjson",xcode/YY),
             ("_NumericsShims",xcode/SHIM)]
    return "".join('module '+name+' {header "'+str(file)+'" export *}\n' for name,file in pairs).encode()


def exact_links(folder, lib):
    out = {}
    for name in RESOURCES:
        link = folder/name
        target = lib/name
        require(link.is_symlink() and os.readlink(link)==str(target) and target.is_dir() and
                target.resolve(strict=True)==target, "wrong_bundle")
        out[name] = B["stamp"](link.lstat())
    return out


def outputs(root, xcode, folder, repeat):
    """Use separate, fresh object directories supplied by a trusted operator."""
    audit = Inventory()
    audit.directory(folder)
    audit.directory(repeat)
    require(folder!=repeat and {p.name for p in repeat.iterdir()}==set(NATIVE), "repeat_set")
    exact = set(NATIVE) | set(RESOURCES) | {"headers","PromptReader.swift","project-probe"}
    require({p.name for p in folder.iterdir()}==exact, "output_set")
    require({p.name for p in audit.directory(folder/"headers").iterdir()}=={"module.modulemap"},
            "header_set")
    links=exact_links(folder,xcode/PRODUCTS)
    audit.read(folder/"headers/module.modulemap",sha256(module_map(root,xcode)).hexdigest())
    audit.read(folder/"PromptReader.swift",SWIFT)
    result={name:macho(audit,folder/name,1) for name in NATIVE}
    require(len(set(result.values()))==6, "duplicate_object")
    require({name:macho(audit,repeat/name,1) for name in NATIVE}==result, "repeat_drift")
    binary = macho(audit,folder/"project-probe",2)
    require(links==exact_links(folder,xcode/PRODUCTS), "changed_bundle")
    audit.close()
    return dict(native_objects=result, repeated=6, binary_sha256=binary, prompt_reader_sha256=SWIFT,
                module_map_verified=True, bundles=3, can_launch=False)


PINNED_ARTIFACTS = {
    "objects": {"count":20, "sha256":"953a9adba7e69fe4fe7ed7253ff4b310f9ea3128f7bfa520f6938478c936b67b"},
    "modules": {"count":51, "sha256":"0a0737932c9aa565dfa1d8c924a409e2f4974544cbdc100f4dd8f844d1119c22"},
    "headers": {"count":33, "sha256":"11c203b16fb74961a7e2fcb01a8520864dffa0610d46223c3b52c2cf368fbd86"},
    "resources": {"count":7, "sha256":"0963fe9ac4bea06a06476a7d8bf525486e32f90f6027755f1bc285f048aa3f66"},
}

def source_receipt(root):
    audit=Inventory()
    packages=sources(audit,root)
    generated=(root/KIT/"PromptReader.swift").read_bytes()+(root/PROBE/"ActiveAudit.swift").read_bytes()
    require(sha256(generated).hexdigest()==SWIFT, "swift_assembly")
    audit.close()
    return dict(serial_source_sha256=SOURCE, native_count=len(NATIVE), generated_sha256=SWIFT,
                pinned_packages=len(packages), required_input_groups=PINNED_ARTIFACTS, can_launch=False)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    opts=p.parse_args()
    try:
        print(json.dumps(source_receipt(opts.source),sort_keys=True))
    except (OSError,KeyError,ValueError):
        raise SystemExit("Serial source does not match the integrated profile.")
