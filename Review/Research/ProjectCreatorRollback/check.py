"""Pinned CPU test only. Never build or invoke a model, Swift, Metal or a reader binary."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"stage.py"))
B,base,read,once,need=[S[k] for k in ("B","BASE","read","once","need")]
read(base/"check.py","6a4708c2692593cd11012683747b400c24193d61155aae1eedeb273703eb200b")
H=runpy.run_path(str(base/"check.py"))
W=B["W"]


def fixture():
    owner=H["fixture"]()
    owner=once(owner,"    bool snapshot(Snapshot& out)",read(HERE/"Consent.inc").decode()+
               "\n    bool snapshot(Snapshot& out)")
    owner=once(owner,"        prompt[0]=1337;",'''        prompt[0]=1337;
        prompt[hit]=3141;
        later=prompt; later[hit]=5555;
        privateInput.fill(7001);''')
    owner=once(owner,"if (ids[0]!=1337 || (consuming && fault==Miss)) return false;",
               '''if (n.slot>2 || n.input.prompt_tokens>(n.slot==2?160:N) ||
            !std::equal(ids,ids+n.input.prompt_tokens,input(n.slot)) ||
            (consuming && fault==Miss)) return false;''')
    owner=once(owner,"x.owners[slot],ids[0],slot","x.owners[slot],5000+slot,slot")
    owner=once(owner,"        ++debits;",'''        const auto& job=c.grant.approved;
        authorized[job.slot]={c.serial,job.request,job.prompt,
            c.assets.prefix?c.assets.prefix:c.assets.tail,c.assets.flight,job.owner,job.route};
        ++debits;''')
    owner=once(owner,"return inactive || (childCancelled",
               "return inactive || (localCancel && c.grant.approved.slot==0) || (childCancelled")
    owner=once(owner,"&gate,&n,owner.prompt.data(),n.input.prompt_tokens",
               "&gate,&n,owner.input(n.slot),n.input.prompt_tokens")
    raw=read(base/"test.cpp","d2b4cf0b8cc879d798c36b315f6c9e20dc2ddddfc7939ae128eccb6ccd0552d3")
    common=raw.decode().split("void shared(uint64_t row) {")
    need(len(common)==2 and "struct Client {" in common[0],"fixture layout")
    return owner,common[0]+read(HERE/"Cases.cpp.in").decode()


def test(engine):
    files=S["overlay"]()
    for name,previous in S["originals"]().items():
        need(files[name].endswith(b"\n#else\n"+previous+b"#endif\n"),"disabled path")
    # Copy only these public portable units. No package build or dependency discovery.
    for path,pin in B["PINS"].items():
        if path.suffix in (".cpp",".h") and path.name not in files:
            files[path.name]=read(path,pin)
    registry=B["REGISTRY"]
    files["SmallUnmap.h"]=read(registry/"SmallUnmap.h",
        "4231f52efcd8a8cc974725cc24d63c369ae224da9d2e49c797df776fb0e4f905")
    files["OscillaProjectBudget.h"]=read(engine/"include/OscillaProjectBudget.h",W["API"])
    files["ProjectBudget.cpp"]=read(engine/"ProjectBudget.cpp",W["STOCK"])
    files["K32.cpp"]=W["budget"](files["ProjectBudget.cpp"])
    owner,cases=fixture()
    files["GateFixture.inc"]=owner.encode()
    files["test.cpp"]=cases.encode()
    result={}
    with TemporaryDirectory(prefix=".cpu-",dir=HERE) as tmp:
        d=Path(tmp)
        for name,data in files.items():
            (d/name).write_bytes(data)
        flags=["c++","-std=c++17","-pthread","-pedantic","-Wall","-Wextra","-Werror","-I."]
        def run(*args,**kw):
            return subprocess.run([*flags,*args],cwd=d,env=dict(os.environ,TMPDIR=tmp,
                                  CLANG_MODULE_CACHE_PATH=tmp+"/cache"),timeout=45,**kw)
        # Calling the new method without a genuine bridge passkey must not compile.
        guard="-D"+S["FLAG"]+"=1"
        code=b'#include "PrefixBridge.h"\n'
        run(guard,"-x","c++","-fsyntax-only","-",input=code,check=True)
        attack=code+b"osc::research::prefix::Registry::CreatorCancellation fake{};\n"
        rejected=run(guard,"-x","c++","-fsyntax-only","-",input=attack,capture_output=True)
        need(rejected.returncode!=0 and b"private" in rejected.stderr,"passkey construction")
        run("-Dosc_project_budget=osc_project_budget_k32","-c","K32.cpp","-o","K32.o",check=True)
        run("-include","SmallUnmap.h","-c","PrefixDrain.cpp",check=True)
        common=["ProjectBudget","MemoryEnvelope","AdmissionMetrics","WidthAdmission","LiveAdmission"]
        run("-c",*(x+".cpp" for x in common),check=True)
        for name,opts in (("control",[]),("guarded",[guard])):
            run(*opts,*(x+".o" for x in common+["K32","PrefixDrain"]),
                "PrefixRegistry.cpp","PrefixBridge.cpp","test.cpp","-o",name,check=True)
            p=subprocess.run([d/name],cwd=d,capture_output=True,timeout=10)
            need(not p.returncode and not p.stderr,"fixture "+name+": "+p.stderr.decode())
            result[name]=json.loads(p.stdout)
        need(all(sha256((d/k).read_bytes()).digest()==sha256(v).digest()
                 for k,v in files.items()),"changed source")
    need(result["control"]["stopped"]==2 and not result["control"]["new_b"] and
         result["guarded"]["new_b"]==4 and result["guarded"]["stopped"]>=20,"coverage")
    return dict(result,overlay=B["D"]["pin"](S["overlay"]()),fixture=B["D"]["pin"](files),
                device=False,live_authority=False,release_qualified=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=HERE.parents[1]/"Sources/OscillaEngine")
    print(json.dumps(test(p.parse_args().engine.resolve(strict=True)),sort_keys=True))
