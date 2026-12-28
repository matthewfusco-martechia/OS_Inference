"""Check both full combined Swift reader configurations without linking or opening a model."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import runpy
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"check.py"))


def typecheck(repo,xcode):
    # Require the same complete source inventory used by the recorded combined trial.
    proof=runpy.run_path(str(HERE.parent/"ProjectCombinedCheck/study.py"))
    proof["trusted"](repo)
    kind,_,source,manifest=C["render"](repo)
    C["check"](kind=="combined", "need combined host")
    dep=xcode/"SourcePackages/checkouts"
    lib=xcode/"Build/Products/Release"
    for package,pin in (("mlx-swift-lm","f7184693987515412daf57f0fc2f4e2066a57524"),
                        ("mlx-swift","7ede4fd6d05f63305c1c0ebf4f8c1909a637c574")):
        rev=subprocess.check_output(["git","-C",str(dep/package),"rev-parse","HEAD"],text=True)
        C["check"](rev.strip()==pin, "changed dependency")
    src=repo/"Research/ProjectSession"
    kit=repo/C["KIT"]
    inc=repo/"Sources/OscillaEngine/include"
    with tempfile.TemporaryDirectory(prefix="check-reader-") as tmp:
        t=Path(tmp)
        (t/"ProjectReader.swift").write_text(source)
        (t/"PromptReader.swift").write_bytes(C["read"](kit/"PromptReader.swift") +
                                               C["read"](src/"ActiveAudit.swift"))
        headers={"OscillaEngine":inc/"OscillaEngine.h","yyjson":dep/"yyjson/src/yyjson.h",
                 "_NumericsShims":dep/"swift-numerics/Sources/_NumericsShims/include/_NumericsShims.h"}
        contents=[]
        for module,path in headers.items():
            C["check"](path.is_file() and not any(x in str(path) for x in '"\\'+"\n"), "invalid header")
            contents.append('module '+module+' {header "'+str(path)+'" export *}')
        (t/"module.modulemap").write_text("\n".join(contents)+"\n")
        kit_sources=["Oscilla.swift","ProjectPlan.swift","ProjectStorage.swift"]
        host_sources=["CheckpointLease","AppleArchive","IsolationContract","AdmissionContract",
                      "StopContract","CombinedPlan","CombinedContract","Probe"]
        command=["swiftc","-typecheck","-target","arm64-apple-macos14.0","-parse-as-library",
                 "-swift-version","5","-DOS_PROJECT_PROBE","-DOS_PROJECT_COMBINED",
                 "-Xcc","-DOS_PROJECT_COMBINED","-Xcc","-I"+str(inc),
                 "-package-name","BaselineBench","-module-name","ProjectProbe",
                 "-module-cache-path",str(t/"Modules"),"-I",str(lib),"-I",str(t),
                 "-Xcc","-I"+str(dep/"mlx-swift/Source/Cmlx/include"),
                 "-import-objc-header",str(src/"ArchiveIO.h"),
                 str(t/"ProjectReader.swift"),str(t/"PromptReader.swift"),
                 *[str(kit/k) for k in kit_sources],*[str(src/(k+".swift")) for k in host_sources]]
        for flags in ([],["-DOS_PROJECT_BACKGROUND_RELEASE"]):
            subprocess.run([*command,*flags],check=True,timeout=90,cwd=t)
        C["check"](sha256((t/"ProjectReader.swift").read_bytes()).hexdigest()==manifest["staged"],
                   "temporary reader changed")
    proof["trusted"](repo)
    return dict(**manifest,checked=["off","on"],source_inventory=proof["NATIVE"],
                linked=False,device_tested=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--combined",type=Path,required=True)
    parser.add_argument("--xcode",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(typecheck(args.combined.resolve(),args.xcode.resolve()),indent=2,sort_keys=True))
