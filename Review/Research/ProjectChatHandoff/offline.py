"""CPU-only fake backend and exact staged C++ admission/decode guards."""
from argparse import ArgumentParser
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"stage.py"))


def excerpt(f):
    engine=f[S["CORE"]+"Engine.cpp"].decode()
    prefix=f[S["CORE"]+"ProjectPrefix.cpp"].decode()
    def part(t,start,end):
        j=t.index(start)
        return t[j:t.index(end,j)]
    # No mmap, checkpoint, GPU, Objective-C or engine build. Supply synthetic
    # descriptors, retaining the original owner, matcher and overlap checks.
    return (part(prefix,"namespace {","// One mapping")+
            part(prefix,"struct OscProjectPrefix {","    OscProjectPrefix(const OscModel")+
            part(prefix,"    size_t complete()","    unsigned char *row")+
            part(prefix,"    bool overlaps(","OscProjectPrefix *osc_project_create")+
            part(engine,"bool oscilla::dynamicDecode","\n}\n#endif")+"\n}\n"+
            part(prefix,'extern "C" bool osc_probe_dynamic_project',"\n#endif"))


def test(base):
    f=S["render"](base)
    S["check"](S["tree"](f)==S["SOURCE"],"unexpected test overlay")
    with tempfile.TemporaryDirectory(dir=HERE,prefix=".offline-") as tmp:
        d=Path(tmp)
        env=dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp+"/cache")
        for name in ("Backend.hpp","BeforeCommit.hpp","DynamicDecode.hpp","PublicBindings.hpp",
                     "include/OscillaEngine.h","include/OscillaProjectBudget.h"):
            (d/Path(name).name).write_bytes(f[S["CORE"]+name])
        (d/"WarmRing.h").write_bytes(f[S["HOST"]+"WarmRing.h"])
        (d/"Bridge.inl").write_text(excerpt(f))
        (d/"fixture.cpp").write_bytes((HERE/"Fixture.cpp").read_bytes())
        subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror","-pedantic",
                        "-DOS_PROJECT_COMBINED","-DOS_PROJECT_DYNAMIC","-DOS_PROJECT_WARM","-DOS_PROJECT_VETO",
                        "fixture.cpp","-o","fixture"],cwd=d,env=env,check=True)
        subprocess.run([d/"fixture"],cwd=d,env=env,check=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    test(p.parse_args().base)
