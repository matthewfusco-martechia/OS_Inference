"""Compile portable CPU tests for the baseline and optional retirement gate."""
from argparse import ArgumentParser
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"stage.py"))


def check(engine):
    engine=Path(engine).resolve(strict=True)
    S["planners"](engine)
    sources=S["render"]()
    fixture=S["fixture"]()
    width=HERE.parent/"ProjectWidthAdmission"
    w=runpy.run_path(str(width/"check.py"))
    raw=w["pinned"](engine/"ProjectBudget.cpp",w["STOCK"])
    for path,pin in w["PIN"].items():
        if path.parent in (w["BASE"],w["METRICS"]):
            w["pinned"](path,pin)
    with TemporaryDirectory(prefix="retirement-") as temp:
        d=Path(temp)
        for name,data in sources.items():
            (d/name).write_bytes(data)
        (d/"k32.cpp").write_bytes(w["budget"](raw))
        (d/"test.cpp").write_bytes((S["LIVE"]/"test.cpp").read_bytes())
        (d/"issuer.cpp").write_bytes(fixture)
        env=dict(os.environ,TMPDIR=temp,CLANG_MODULE_CACHE_PATH=temp+"/cache")
        opts=["-Wall","-Wextra","-Werror","-pedantic","-I",engine/"include",
              "-I",d,"-I",w["BASE"],"-I",w["METRICS"],"-I",width]
        cxx=["c++","-std=c++17",*opts]
        def run(*args,**kwargs):
            subprocess.run(args,cwd=d,env=env,timeout=45,check=True,**kwargs)
        run(*cxx,"-Dosc_project_budget=osc_project_budget_k32","-c","k32.cpp","-o","k32.o")
        objects=["k32.o"]
        for src in (engine/"ProjectBudget.cpp",w["BASE"]/"MemoryEnvelope.cpp",
                    w["METRICS"]/"AdmissionMetrics.cpp",width/"WidthAdmission.cpp"):
            obj=src.stem+".o"
            run(*cxx,"-c",src,"-o",obj)
            objects.append(obj)
        for value,name in ((0,"test"),(1,"issuer")):
            flag=f'-D{S["FLAG"]}={value}'
            run("cc","-std=c11",*opts,flag,"-x","c","-fsyntax-only","-",
                input=b'#include "LiveAdmission.h"\n')
            run(*cxx,flag,"LiveAdmission.cpp",name+".cpp",*objects,"-o",name)
            run(d/name)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=HERE.parents[1]/"Sources/OscillaEngine")
    check(p.parse_args().engine)
