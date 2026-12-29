"""CPU-only check of the pinned partial-layer continuation. No SDK frameworks."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "DecodeContinuation"
STAGE = "b32cb5f1b5a3f38e83d3aa925d5be1b5db21cad4eb051ba77e63b002615727f4"
RENDER = "ae638c4cbc8a5bd5b0e660e792750f4191dd539aa2d8c57effd85b71cc0a29db"
EXTRACTED = "0f76dde0a937bcb8ec8633134abe76b356e3a791d311a5719c8e4a09beaab987"
HARNESS = "660597ebc4af1047200e5ea9a6c8e730ea700672da947e462c84552d8f93aa90"
COUNTS = dict(sessions=333,accepted=63,refused=270,invalid_uses=54)
ENGINE = "Sources/OscillaEngine/"
METAL = ENGINE+"Metal/MetalBackend.mm"
WARM = "Research/ProjectSession/WarmRing.h"
HEADERS = [WARM] + [ENGINE+n for n in ("Backend.hpp","BeforeCommit.hpp","DynamicDecode.hpp",
            "include/OscillaEngine.h","include/OscillaProjectBudget.h")]
METHODS = ENGINE+"Engine.cpp"


def require(test, message):
    if not test:
        raise ValueError(message)


def authenticated():
    script = BASE / "stage.py"
    require(script.resolve(strict=True) == script and sha256(script.read_bytes()).hexdigest() == STAGE,
            "unknown source generator")
    return runpy.run_path(str(script))


def part(source, start, end):
    require(source.count(start) == 1, "source anchor changed")
    rest = source.split(start)[1]
    require(rest.count(end) == 1, "source end changed")
    return start+rest.split(end)[0]


def guards(source):
    """Extract the actual C++ portions. Only replace Apple encoder transport."""
    initial = part(source, "        unsigned lower=0;", "        if (lower==0) {")
    loop = part(source, "#ifdef OS_PROJECT_VETO\n            if (check && check->split && !last",
                "        }\n        proj(output,xf,logits")
    for tag, stub in (
        ("[enc endEncoding];",""),
        ("[cb commit];","cb.status = InFlight;"),
        ("[cb waitUntilCompleted];","drainPart(i+1);"),
        ("cb = [queue commandBuffer];","cb = Command{};"),
        ("enc = [cb computeCommandEncoder];","enc = true;"),
        ("enc != nil","enc")):
        require(loop.count(tag)==1, "changed transport")
        loop=loop.replace(tag,stub)
    final=part(source, "#ifdef OS_PROJECT_VETO\n        if (check) {\n            bool idle = true;",
               "        commands[s] = cb;")
    require('return abandon(i+1);' in loop and 'return abandon(40);' in final and
            'check->cut->take(' in initial and 'check->cut->save(' in initial,
            "missing native decision")
    return dict(initial=initial, loop=loop, final=final)


def sources(mapping):
    # Recalculate with the actual pinned helper. The check also binds all files
    # whose integration remains outside the CPU test, including host and leases.
    origin = authenticated()
    require(origin["digest"](mapping) == RENDER, "unrecognized source map")
    extracted={Path(k).name:mapping[k] for k in HEADERS}
    engine = mapping[METHODS].decode()
    model=part(engine, "struct OscModel {", "bool osc_prepare_project(")
    entry=engine[engine.index("static bool generate("):]
    require(entry.endswith("\n}\n#endif\n") and entry.count("bool oscilla::dynamicDecode(")==1 and
            entry.count("bool oscilla::projectDecode(")==1, "incomplete entrypoints")
    extracted["engine.inc"]=(model+entry).encode()
    for k,code in guards(mapping[METAL].decode()).items():
        extracted[k+".inc"]=code.encode()
    require(digest(extracted)==EXTRACTED, "wrong extraction")
    return extracted


def digest(files):
    return sha256(json.dumps({k:sha256(v).hexdigest() for k,v in files.items()},
                  sort_keys=True,separators=(",",":")).encode()).hexdigest()


def harness():
    host={n:(HERE/n).read_bytes() for n in ("abi.h","abi.c","fake.cpp")}
    require(digest(host)==HARNESS,"unrecognized test host")
    return host


def validate(result):
    require(type(result) is dict and set(result)==set(COUNTS) and
            all(type(v) is int for v in result.values()) and result==COUNTS,
            "incomplete case matrix")
    return result


def compile_test():
    files=sources(authenticated()["render"]())
    host_files=harness()
    flags=["-I.","-DOS_PROJECT_DYNAMIC","-DOS_PROJECT_WARM","-DOS_PROJECT_VETO",
           "-DOS_PROJECT_COMBINED","-Wall","-Wextra","-Werror","-O0"]
    with tempfile.TemporaryDirectory(dir=HERE,prefix="cpu-") as host:
        dest=Path(host)
        for name,data in {**files,**host_files}.items():
            (dest/name).write_bytes(data)
        # No inherited build flags, dependency lookup, model paths or queue state.
        env=dict(PATH="/usr/bin:/bin",HOME=host,TMPDIR=host,CLANG_MODULE_CACHE_PATH=host+"/modules")
        def run(*cmd):
            return subprocess.run(cmd,cwd=dest,check=True,env=env,text=True,
                                  stdout=subprocess.PIPE,timeout=35).stdout
        run("/usr/bin/cc","-std=c11",*flags,"-c","abi.c","-o","abi.o")
        run("/usr/bin/c++","-std=c++17",*flags,"fake.cpp","abi.o","-o","cpu")
        result=json.loads(run("./cpu"))
    return dict(stage=STAGE,render=RENDER,extracted=digest(files),harness=HARNESS,results=validate(result),
                metal=False,swift=False,admission=False)


if __name__=="__main__":
    print(json.dumps(compile_test(),sort_keys=True,indent=2))
