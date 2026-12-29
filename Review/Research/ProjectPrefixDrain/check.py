"""CPU tests of the actual prefix translation unit, with no backend or model."""
from argparse import ArgumentParser
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"stage.py"))
PINS={
    "Backend.hpp":"e1ad7e0247922c9e592038438853f274e261edb30d210a697981c7dc5b95536c",
    "ProjectPrefix.cpp":"df2f6ac0c55969d00c2c281f29db6140c87fac309aa163cfbeb8136a72ea923d",
    "include/OscillaEngine.h":"c75e7cb40e18e1272fbc78d366019d82deb270c99f919fed4dd5f67a3b0aa1b4",
    "include/OscillaProjectBudget.h":"d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
}


def fixture(engine,row):
    files={key:S["read"](engine/key,pin) for key,pin in PINS.items()}
    old=files["ProjectPrefix.cpp"]
    if row==48640:
        # Exact two plane-width changes of ProjectSharedKeys in this file.
        old=S["once"](old,b'i % 3 == 0 ? 64 : 4',b'i % 3 == 0 ? 64 : (i % 6 < 3 ? 8 : 4)')
        old=S["once"](old,b'2 * (64 + 4 + 4)',b'(64 + 8 + 8 + 64 + 4 + 4)')
    files["ProjectPrefix.cpp"],files["Backend.hpp"]=S["native"](old,files["Backend.hpp"])
    S["need"](files["ProjectPrefix.cpp"].endswith(b"#else\n"+old+b"#endif\n"),"lost fallback")
    return files


def full(combined,layout):
    files=S["sources"](combined,layout)
    core=S["CORE"]
    reader=next(x for key,x in files.items() if key.endswith("/ProjectReader.swift"))
    metal=files[core+"Metal/MetalBackend.mm"]
    block=metal.split(b"deallocator:^(void *address, NSUInteger length) {",1)[1].split(b"}];",1)[0]
    S["need"](block.strip()==b"osc::drain::returned(token.get(), address, length);",
              "Metal captured an owner")
    S["need"](b"osc_prefix_wrapped(token.get(), view != nil);" in metal and
              b"projectCache.push_back(wrap(const_cast<void *>(plane.data), plane.bytes));" in metal,
              "Metal failure or control")
    S["need"](reader.count(b"withExtendedLifetime(self) { osc_prefix_return_mlx(borrow.raw) }")==1 and
              reader.count(b"osc_prefix_wrapped(borrow.raw, wrapped)")==1 and
              reader.count(b"deinit { osc_prefix_dispose(raw) }")==1,"MLX lifetime")
    S["need"](files[core+"ProjectPrefix.cpp"].count(b"project.observed = p;")==2,
              "initial and resume must be covered")
    print(layout,S["pin"](files),flush=True)
    return {key:files[core+key] for key in PINS}


def test(engine,combined):
    for layout,row in [("g64",46080),("k32",48640)]:
        files=full(combined.resolve(strict=True),layout) if combined else fixture(engine.resolve(strict=True),row)
        with TemporaryDirectory(dir=HERE,prefix=".test-") as temp:
            d=Path(temp)
            for key,raw in files.items():
                (d/Path(key).name).write_bytes(raw)
            def run(*args,**kw):
                subprocess.run(args,check=True,cwd=d,env=dict(os.environ,TMPDIR=temp,
                               CLANG_MODULE_CACHE_PATH=temp+"/cache"),timeout=30,**kw)
            opts=["-pedantic","-Wall","-Wextra","-Werror","-I",d,"-I",HERE]
            run("cc","-std=c11",*opts,"-x","c","-fsyntax-only","-",
                input=b'#include "OscillaEngine.h"\n#include "PrefixDrain.h"\n')
            cc=["c++","-std=c++17",*opts,"-pthread","-DOS_PROJECT_PREFIX_DRAIN","-DTEST_ROW="+str(row)]
            if combined:
                cc.append("-DOS_PROJECT_COMBINED")
            for source,obj in [(d/"ProjectPrefix.cpp","prefix.o"),(HERE/"PrefixDrain.cpp","drain.o")]:
                run(*cc,"-include",HERE/"Spy.h","-c",source,"-o",obj)
            run(*cc,HERE/"test.cpp","prefix.o","drain.o","-o","witness")
            run(d/"witness")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=HERE.parents[1]/"Sources/OscillaEngine")
    p.add_argument("--combined",type=Path,help="check both full overlays on the private pinned sibling")
    args=p.parse_args()
    test(args.engine,args.combined)
