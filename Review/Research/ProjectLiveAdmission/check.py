"""Build the CPU-only C ABI and C++ test with the real pinned budget implementations."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory


HERE=Path(__file__).resolve().parent
WIDTH=HERE.parent/"ProjectWidthAdmission"
HELPER=WIDTH/"check.py"
if HELPER.resolve()!=HELPER or sha256(HELPER.read_bytes()).hexdigest()!="0aac1f9aa961491ab6c9468853499c603f65547f4af364f024bedf087ec9a8db":
    raise ValueError("unknown admission compiler")
W=runpy.run_path(str(HELPER))


def test(engine,swift=False):
    engine=Path(engine).resolve(strict=True)
    include=engine/"include"
    raw=W["pinned"](engine/"ProjectBudget.cpp",W["STOCK"])
    W["pinned"](include/"OscillaProjectBudget.h",W["API"])
    W["pinned"](WIDTH/"WidthAdmission.h","d348fda377b072c9b154295fbf2b8aae86480fa3035a06d9a09a40e70cb19a77")
    W["pinned"](WIDTH/"WidthAdmission.cpp","a32991dbc921234963bc3ae5222248927287a9899743113c06a22dd14f9552ec")
    for path,pin in W["PIN"].items():
        if path.parent in (W["METRICS"],W["BASE"]):
            W["pinned"](path,pin)
    with TemporaryDirectory(dir=HERE,prefix=".test-") as temp:
        d=Path(temp)
        (d/"k32.cpp").write_bytes(W["budget"](raw))
        opts=["-Wall","-Wextra","-Werror","-pedantic","-I",include,"-I",HERE]
        cxx=["c++","-std=c++17",*opts,"-I",W["BASE"],"-I",W["METRICS"],"-I",WIDTH]
        def run(*args,**kw):
            subprocess.run(args,check=True,cwd=d,env=dict(os.environ,TMPDIR=temp,
                           CLANG_MODULE_CACHE_PATH=temp+"/cache"),timeout=30,**kw)
        run("cc","-std=c11",*opts,"-x","c","-fsyntax-only","-",input=b'#include "LiveAdmission.h"\n')
        run(*cxx,"-Dosc_project_budget=osc_project_budget_k32","-c","k32.cpp","-o","k32.o")
        run(*cxx,engine/"ProjectBudget.cpp","k32.o",W["BASE"]/"MemoryEnvelope.cpp",
            W["METRICS"]/"AdmissionMetrics.cpp",WIDTH/"WidthAdmission.cpp",HERE/"LiveAdmission.cpp",
            HERE/"test.cpp","-o","check")
        run(d/"check")
        if not swift:
            return
        # Keep the stock and narrow functions visible to the C++ guard at
        # the same time. Only the active host layout has the public C name.
        objects=["k32.o"]
        for src in (engine/"ProjectBudget.cpp",W["BASE"]/"MemoryEnvelope.cpp",
                    W["METRICS"]/"AdmissionMetrics.cpp",WIDTH/"WidthAdmission.cpp",
                    HERE/"LiveAdmission.cpp",HERE/"test.cpp"):
            obj=src.stem+".o"
            run(*cxx,"-Dosc_project_budget=osc_project_budget_g64","-DOSC_LIVE_SWIFT_TEST",
                "-c",src,"-o",obj)
            objects.append(obj)
        for label,src,flags in (("g64",engine/"ProjectBudget.cpp",[]),
                                ("k32","k32.cpp",["-DEXPECT_K32"])):
            run(*cxx,"-c",src,"-o","host.o")
            run("swiftc","-parse-as-library","-swift-version","5","-module-cache-path",d/"modules",
                "-Xcc","-I"+str(include),"-import-objc-header",HERE/"BridgeTest.h",
                *flags,HERE/"BridgeTest.swift","host.o",*objects,"-lc++","-o",label)
            run(d/label)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=HERE.parents[1]/"Sources/OscillaEngine")
    p.add_argument("--swift",action="store_true",help="link and execute the two Mac CPU bridge tests")
    args=p.parse_args()
    test(args.engine,args.swift)
