"""Type-check the full Swift reader and C boundary for both layouts. Never link or run it."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
tests = runpy.run_path(str(HERE/"test_reader.py"))
R, PINS = tests["R"], tests["PINS"]
G, K = R["G"], R["K"]
require = K["require"]
digest = K["digest"]
HEADER = "90eac3917900450a66592ebbf504d75a0e6027f23c952cd7d9427ae140a0ef2b"


def sources(repo, layout):
    keys, manifest = K["compose"](repo)
    require(digest(K["encode"](manifest)) == R["PARENT"], "key source changed")
    files = keys if layout=="k32" else G["inventory"](repo)
    body = R["render"](repo,layout)
    require(digest(body)==PINS[layout], "reader changed")
    files[G["READER"]] = body
    header = K["read"](HERE/"LiveAdmission.h")
    require(digest(header)==HEADER, "ABI changed")
    files["Sources/OscillaEngine/include/LiveAdmission.h"] = header
    return {k:v for k,v in files.items() if k.endswith((".swift",".h"))}


def check(repo, xcode):
    dep = xcode/"SourcePackages/checkouts"
    lib = xcode/"Build/Products/Release"
    deps = {"mlx-swift-lm":"f7184693987515412daf57f0fc2f4e2066a57524",
            "mlx-swift":"7ede4fd6d05f63305c1c0ebf4f8c1909a637c574"}
    def verify_deps():
        for name,pin in deps.items():
            rev=subprocess.check_output(["git","-C",str(dep/name),"rev-parse","HEAD"],text=True)
            require(rev.strip()==pin,"dependency changed")
    verify_deps()
    matched = []
    for layout in ("g64","k32"):
        files = sources(repo,layout)
        with TemporaryDirectory(prefix="admission-check-") as tmp:
            root = Path(tmp).resolve()
            kit = root/G["KIT"]
            src = root/G["HOST"]
            inc = root/"Sources/OscillaEngine/include"
            for name,data in files.items():
                path = root/name
                require(path.resolve().is_relative_to(root),"unexpected source")
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(data)
            prompt = (kit/"PromptReader.swift").read_bytes()+(src/"ActiveAudit.swift").read_bytes()
            (root/"PromptReader.swift").write_bytes(prompt)
            modules = {"OscillaEngine":[inc/"OscillaEngine.h",inc/"LiveAdmission.h"],
                       "yyjson":[dep/"yyjson/src/yyjson.h"],
                       "_NumericsShims":[dep/"swift-numerics/Sources/_NumericsShims/include/_NumericsShims.h"]}
            declarations=[]
            for module,paths in modules.items():
                require(all(p.is_file() and not any(c in str(p) for c in '"\\\n') for p in paths),"invalid header")
                body=" ".join('header "'+str(p)+'"' for p in paths)
                declarations.append("module "+module+" { "+body+" export * }")
            (root/"module.modulemap").write_text("\n".join(declarations)+"\n")
            host=["CheckpointLease","AppleArchive","IsolationContract","AdmissionContract",
                  "StopContract","CombinedPlan","CombinedContract","Probe"]
            cmd=["swiftc","-typecheck","-target","arm64-apple-macos14.0","-parse-as-library",
                 "-swift-version","5","-DOS_PROJECT_PROBE","-DOS_PROJECT_COMBINED",
                 "-Xcc","-DOS_PROJECT_COMBINED","-Xcc","-I"+str(inc),
                 "-package-name","BaselineBench","-module-name","ProjectProbe",
                 "-module-cache-path",str(root/"Modules"),"-I",str(lib),"-I",str(root),
                 "-Xcc","-I"+str(dep/"mlx-swift/Source/Cmlx/include"),
                 "-import-objc-header",str(src/"ArchiveIO.h"),
                 str(kit/"ProjectReader.swift"),str(root/"PromptReader.swift"),
                 *[str(kit/(n+".swift")) for n in ("Oscilla","ProjectPlan","ProjectStorage")],
                 *[str(src/(n+".swift")) for n in host]]
            for enabled in (False,True):
                flags=["-DOS_PROJECT_BACKGROUND_RELEASE","-DOS_PROJECT_LIVE_ADMISSION"] if enabled else []
                subprocess.run([*cmd,*flags],check=True,timeout=90,cwd=root)
                matched.append(dict(layout=layout,enabled=enabled,reader=PINS[layout]))
            require(files==sources(repo,layout) and
                    all((root/name).read_bytes()==data for name,data in files.items()) and
                    (root/"PromptReader.swift").read_bytes()==prompt,"source changed")
    verify_deps()
    return dict(checked=matched,source_inventory=G["NATIVE"],header=HEADER,
                dependencies=deps,linked=False,device_tested=False,release_qualified=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--combined",type=Path,required=True)
    p.add_argument("--xcode",type=Path,required=True)
    options=p.parse_args()
    print(json.dumps(check(options.combined.resolve(strict=True),options.xcode.resolve(strict=True)),
                     indent=2,sort_keys=True))
