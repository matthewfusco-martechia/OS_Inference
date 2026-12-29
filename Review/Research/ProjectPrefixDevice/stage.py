"""Build a metadata-only, bounded MLX and Metal owner-lifetime probe."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import os
import runpy
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DRAIN=HERE.parent/"ProjectPrefixDrain"
ROWS={"g64":46080,"k32":48640}
SWIFT=["MLX","Cmlx","ComplexModule","Numerics","RealModule","_NumericsShims"]


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path,pin=None):
    check(path.resolve()==path and path.is_file(),"noncanonical source")
    raw=path.read_bytes()
    check(pin is None or sha256(raw).hexdigest()==pin,"source pin")
    return raw


def canonical(v):
    return json.dumps(v,sort_keys=True,allow_nan=False,separators=(",",":")).encode()+b"\n"


def sha(raw):
    return sha256(raw).hexdigest()


def module(path,pin):
    read(path,pin)
    return SimpleNamespace(**runpy.run_path(str(path)))


S=module(HERE.parent/"ProjectFollowUpReview/stage.py",
         "de95e4a892a7806b62c144ca9e8360a0ec5f797d0295a2f5c5c2cf69f9fbb36c")
D=module(DRAIN/"stage.py","19ff5893b990c3af69679dce84b154ce47acf84a6a94af46662eece6f7d65725")
C=module(DRAIN/"check.py","f17e55ba6722fb946b962967fb8bb8136daa1ea390158cca636f6ceb2e649580")
PINS={
    "g64":"3f498626afb6fa3332327092d9d900542ff1fd56340171eeadbe51a3ffcfb7ea",
    "k32":"94caff5994b36153ba511c718125daf83fb02fe07887c61f626cbb192eff99ec",
}


def take(body,a,b):
    check(a in body and b in body.split(a,1)[1],"missing bridge method")
    return a+body.split(a,1)[1].split(b,1)[0]


def render(combined,layout):
    # The ABI fixture uses the portable prefix translation unit. The view and
    # Metal wrapper come verbatim from the corresponding combined overlay.
    files=D.sources(combined,layout)
    check(D.pin(files)==PINS[layout],"native sources")
    reader,=[v.decode() for k,v in files.items() if k.endswith("/ProjectReader.swift")]
    rows=take(reader,"    func view(_ index: Int) throws -> UnsafeRawPointer {","\n}\n")
    check("func rows(" in rows and "osc_prefix_borrow_mlx" in rows and "return plane[" in rows,
          "reader slice")
    layout_code=take(reader,"private let rowLayout:", "private func privateCache(")
    borrow=read(DRAIN/"Reader.swift.in").decode().split("private final class ProjectPlaneBorrow {")
    check(len(borrow)==2,"borrow owner")
    body=read(HERE/"Run.swift").decode()
    for k,v in {"// INSERT_LAYOUT":layout_code,
                "// INSERT_BORROW":"private final class ProjectPlaneBorrow {"+borrow[1],
                "// INSERT_VIEW":rows,"TEST_BYTES":str(ROWS[layout]*512)}.items():
        body=D.once(body,k,v)
    fixture=C.fixture(ROOT/"Sources/OscillaEngine",ROWS[layout])
    out={Path(k).name:v for k,v in fixture.items()}
    for k in ["PrefixDrain.h","PrefixDrain.cpp"]:
        out[k]=read(DRAIN/k)
    for k in ["Harness.h","Harness.mm"]:
        out[k]=read(HERE/k)
    out["Metal.inc"]=read(DRAIN/"Metal.mm.in")
    out["Run.swift"]=body.encode()
    check(out["Metal.inc"] in files[D.CORE+"Metal/MetalBackend.mm"] and
          out["PrefixDrain.cpp"]==files[D.CORE+"PrefixDrain.cpp"],"wrapper changed")
    check(set(out)=={"PrefixDrain.cpp","PrefixDrain.h","Harness.h","Harness.mm","Metal.inc",
                     "Backend.hpp","Run.swift","ProjectPrefix.cpp","OscillaEngine.h","OscillaProjectBudget.h"},
          "source set")
    return out


def inputs(files):
    return sha(canonical({k:sha(v) for k,v in files.items()}))


def materialize(files,d):
    for name,data in files.items():
        with (d/name).open("xb") as f:
            f.write(data)
    numerics=S.HEADERS["_NumericsShims"]
    check('"' not in str(numerics) and numerics.is_file(),"header")
    modules='module Witness { header "Harness.h" export * }\n'
    modules+=f'module _NumericsShims {{ header "{numerics}" export * }}\n'
    with (d/"module.modulemap").open("x") as f:
        f.write(modules)


def compile_one(d,layout,verify):
    files=render(ROOT.parent/"project-combined",layout)
    materialize(files,d)
    target=["-target","arm64-apple-macos14.0"]
    flag="-DOS_PROJECT_PREFIX_DRAIN"
    env={k:os.environ[k] for k in ("HOME","TMPDIR","PATH","LANG","DEVELOPER_DIR") if k in os.environ}
    env["CLANG_MODULE_CACHE_PATH"]=str(d/"cache")
    def run(*argv):
        subprocess.run(argv,shell=False,cwd=d,env=env,check=True,timeout=90)
    objs=[]
    for name in ("ProjectPrefix.cpp","PrefixDrain.cpp","Harness.mm"):
        obj=name+".o"
        run("/usr/bin/clang++",*target,"-std=c++17","-O2",flag,"-DTEST_ROW="+str(ROWS[layout]),
            "-I",d,*(["-fobjc-arc"] if name.endswith(".mm") else []),name,
            *(["-fsyntax-only"] if verify else ["-c","-o",obj]))
        objs.append(obj)
    src=["/usr/bin/swiftc",*target,"-parse-as-library","-swift-version","5",flag,"-O",
         "-module-cache-path",d/"SwiftModules","-I",S.LIB,"-I",d,"-Xcc","-I"+str(S.CMLX),
         "-module-name","PrefixCheck","Run.swift"]
    if verify:
        run(*src,"-typecheck")
    else:
        (d/S.BUNDLES[0]).symlink_to(S.LIB/S.BUNDLES[0])
        run(*src,*objs,*(S.LIB/(name+".o") for name in SWIFT),"-lc++",
            "-Xlinker","-dead_strip","-Xlinker","-rpath","-Xlinker","/usr/lib/swift",
            "-framework","Foundation","-framework","Metal","-framework","Accelerate","-o","prefix-probe")
    check(all(read(d/k)==v for k,v in files.items()),"source drift")
    return dict(source=inputs(files),exe=None if verify else sha(read(d/"prefix-probe")))


def verify():
    S.staged()
    out={}
    for layout in ROWS:
        with TemporaryDirectory(prefix="prefix-interface-") as tmp:
            out[layout]=compile_one(Path(tmp).resolve(),layout,True)
    return out


if __name__=="__main__":
    print(canonical(verify()).decode(),end="")
