"""Optional macOS typecheck of both full Swift readers, using existing Release modules only."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import runpy
import subprocess

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"stage.py"))
D,need,read=S["D"],S["need"],S["read"]
INVENTORY={"g64":"10f26d1752c066f112a16090ee6ffcc4dc9eefb17cc7c38d71f7c361fd75f0d7",
           "k32":"5e8c7e8de0c08776c2372aa263a49232be80111731d2dd96522930496c5effd9"}
PACKAGES={"mlx-swift-lm":"f7184693987515412daf57f0fc2f4e2066a57524",
          "mlx-swift":"7ede4fd6d05f63305c1c0ebf4f8c1909a637c574"}


def dependency_metadata(xcode):
    # The package manager's reported resolution is a consistency check,
    # not an assertion that the local binaries were built from these sources.
    raw=read(xcode/"SourcePackages/workspace-state.json")
    deps=json.loads(raw)["object"]["dependencies"]
    for name,revision in PACKAGES.items():
        found=[d["state"]["checkoutState"]["revision"] for d in deps
               if d["packageRef"]["identity"]==name]
        need(found==[revision],"different dependency "+name)
    return sha256(raw).digest()


def check(repo,xcode):
    pkg=dependency_metadata(xcode)
    headers=xcode/"SourcePackages/checkouts"
    lib=xcode/"Build/Products/Release"
    need(lib.is_dir(),"missing existing Release modules")
    for layout,h in INVENTORY.items():
        files=S["sources"](repo,layout)
        need(D["pin"](files)==h,"source inventory")
        with TemporaryDirectory(dir=HERE,prefix=".types-") as tmp:
            root=Path(tmp).resolve()
            for k,data in files.items():
                dest=root/k
                need(dest.resolve().is_relative_to(root),"source escape")
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(data)
            kit=root/"Apps/BaselineBench/Sources/OscillaSessionKit"
            src=root/"Research/ProjectSession"
            inc=root/S["core"]/"include"
            (root/"PromptReader.swift").write_bytes(read(kit/"PromptReader.swift")+read(src/"ActiveAudit.swift"))
            modules={"OscillaEngine":[inc/n for n in
                        ("OscillaEngine.h","LiveAdmission.h","PrefixDrain.h","PrefixBridge.h")],
                     "yyjson":[headers/"yyjson/src/yyjson.h"],
                     "_NumericsShims":[headers/"swift-numerics/Sources/_NumericsShims/include/_NumericsShims.h"]}
            blocks=[]
            for name,paths in modules.items():
                need(all(p.is_file() and not set('"\\\n').intersection(str(p)) for p in paths),"invalid headers")
                blocks.append("module "+name+" { "+" ".join('header "'+str(p)+'"' for p in paths)+" export * }")
            (root/"module.modulemap").write_text("\n".join(blocks)+"\n")
            cmd=["swiftc","-typecheck","-target","arm64-apple-macos14.0","-parse-as-library",
                 "-swift-version","5","-DOS_PROJECT_PROBE","-DOS_PROJECT_COMBINED",
                 "-Xcc","-DOS_PROJECT_COMBINED","-Xcc","-I"+str(inc),
                 "-package-name","BaselineBench","-module-name","ProjectProbe",
                 "-module-cache-path",str(root/"Modules"),"-I",str(lib),"-I",str(root),
                 "-Xcc","-I"+str(headers/"mlx-swift/Source/Cmlx/include"),
                 "-import-objc-header",str(src/"ArchiveIO.h"),str(root/"PromptReader.swift"),
                 *[str(kit/(n+".swift")) for n in ("ProjectReader","Oscilla","ProjectPlan","ProjectStorage")],
                 *[str(src/(n+".swift")) for n in ("CheckpointLease","AppleArchive","IsolationContract",
                    "AdmissionContract","StopContract","CombinedPlan","CombinedContract","Probe")]]
            for flags in ([],["-DOS_PROJECT_BACKGROUND_RELEASE","-DOS_PROJECT_LIVE_ADMISSION",
                              "-DOS_PROJECT_PREFIX_DRAIN","-DOS_PROJECT_PREFIX_BRIDGE"]):
                subprocess.run([*cmd,*flags],check=True,cwd=root,timeout=90,env=dict(os.environ,TMPDIR=tmp))
            need(files==S["sources"](repo,layout) and all(read(root/k)==v for k,v in files.items()),
                 "source changed")
    need(pkg==dependency_metadata(xcode),"resolution changed")
    return dict(inventories=INVENTORY,packages=PACKAGES,swift=["off","on"],linked=False,
                device_tested=False,release_qualified=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for flag in ("--combined","--xcode"):
        p.add_argument(flag,type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(check(a.combined.resolve(strict=True),a.xcode.resolve(strict=True)),sort_keys=True))
