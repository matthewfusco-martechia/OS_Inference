"""Check the guarded Swift, C++, and Metal host interfaces, without linking or inference."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"stage.py"))
LIVE = runpy.run_path(str(S["LIVE"]/"typecheck.py"))
G = LIVE["G"]
require = S["need"]
PINS = {
    "g64":"3f498626afb6fa3332327092d9d900542ff1fd56340171eeadbe51a3ffcfb7ea",
    "k32":"94caff5994b36153ba511c718125daf83fb02fe07887c61f626cbb192eff99ec",
}


def sources(repo, layout):
    files = S["sources"](repo,layout)
    require(S["pin"](files)==PINS[layout],"changed native inputs")
    return files


def host_sources(root,inc,flags):
    # Check the actual backend in addition to the private CPU fixture.
    units=("ProjectPrefix.cpp","PrefixDrain.cpp","Metal/MetalBackend.mm")
    for unit in units:
        objc=["-fobjc-arc"] if unit.endswith(".mm") else []
        subprocess.run(["clang++","-fsyntax-only","-std=c++17","-target","arm64-apple-macos14.0",
                        "-DNDEBUG","-fvisibility=hidden","-DOS_PROJECT_COMBINED","-I"+str(inc),
                        *flags,*objc,str(inc.parent/unit)],check=True,timeout=90,cwd=root)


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
        with TemporaryDirectory(prefix="prefix-check-") as tmp:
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
            modules = {"OscillaEngine":[inc/"OscillaEngine.h",inc/"LiveAdmission.h",inc/"PrefixDrain.h"],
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
                flags=["-DOS_PROJECT_BACKGROUND_RELEASE","-DOS_PROJECT_LIVE_ADMISSION",
                       "-DOS_PROJECT_PREFIX_DRAIN"] if enabled else []
                host_sources(root,inc,flags)
                subprocess.run([*cmd,*flags],check=True,timeout=90,cwd=root)
                matched.append(dict(layout=layout,enabled=enabled,inventory=PINS[layout],host_units=3))
            require(files==sources(repo,layout) and
                    all((root/name).read_bytes()==data for name,data in files.items()) and
                    (root/"PromptReader.swift").read_bytes()==prompt,"source changed")
    verify_deps()
    return dict(checked=matched,source_inventory=G["NATIVE"],
                dependencies=deps,linked=False,device_tested=False,release_qualified=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--combined",type=Path,required=True)
    p.add_argument("--xcode",type=Path,required=True)
    options=p.parse_args()
    print(json.dumps(check(options.combined.resolve(strict=True),options.xcode.resolve(strict=True)),
                     indent=2,sort_keys=True))
