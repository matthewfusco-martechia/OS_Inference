"""Only the public portable C++17 fixture, with a one-page prefix substitute."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile


HERE=Path(__file__).resolve().parent
R=HERE.parent/"ProjectCreatorRollback"
PINS={
    "stage.py":"b1bccf5ee061342e3372fc1ee2b8abfa2decc2718bdd1cc0138cdaaa819ea825",
    "check.py":"680503464d44e849d107ca3820ea5b139836163030578c3206e1192522dd7b53",
    "Cases.cpp.in":"31b4bbe7df84733fb432da8f33874417312bdf568e0efb554400363046656567",
    "Consent.inc":"208bc34c9d3b7511d79b0e71d06575b64febbc1d8fb2bd3d484ecc694b500e0a",
    "Confirm.cpp.in":"0c89b0871c24d30954d0078ae9c7547c0df7b0a7dd09ad64a06ac44f14fd4aa1",
    "Close.cpp.in":"e3d534161958692b86eb5b7a5b62b33ce1818b1c404c91d299eaa476b9c511ee",
}
for name,pin in PINS.items():
    path=R/name
    if path!=path.resolve() or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed rollback dependency "+name)
F=runpy.run_path(str(R/"check.py"))
S,B,W,read,once,need=[F[k] for k in ("S","B","W","read","once","need")]
inventory=B["D"]["pin"]
OVERLAY="48b0d7f8a6502047f695d4627cf5b0af1ea7da5f48bd066b9f1ae5fdfb819925"


def owner_files():
    return {name:read(HERE/name) for name in ("CreatorOwner.h","CreatorOwner.cpp")}


def fixture():
    # Use the exact existing Gate, host mocks, Bridge and Registry. Only the
    # test host acquires synthetic credentials and acknowledges synthetic debits.
    owner,body=F["fixture"]()
    owner=once(owner,"    unsigned confirms=0;",'''    unsigned confirms=0;
    osc::research::custody::History custody{*this};
    osc::research::custody::Presented offered{};
    bool scalarControl=false, revokeAtAck=false;''')
    owner=once(owner,"        ++debits;",'''        if (job.slot==1) return false;
        auto& signal=job.slot?offered.child:offered.creator;
        signal=custody.issue(c);
        if (!signal) return false;
        ++debits;''')
    owner=once(owner,"        return inactive || (localCancel",'''        if (!scalarControl) {
            const auto& p=c.grant.approved.slot?offered.child:offered.creator;
            return !inactive && p && p->current()?now:0;
        }
        return inactive || (localCancel''')
    owner=once(owner,"        auto r=committed;",'''        if (!scalarControl) return custody.retained<RetainedChatReceipt>(offered,s);
        auto r=committed;''')
    owner=once(owner,"    bool mayDetach(const Identity&,const OscLiveHeld&,uint32_t) noexcept override { return permission; }",
               '''    bool mayDetach(const Identity& i,const OscLiveHeld& h,uint32_t mask) noexcept override {
        return permission && !inactive && custody.permitsDetach(offered,s,i,h,mask);
    }''')
    owner=once(owner,"        if (proof.retiredPrefix) {",'''        if (!scalarControl) {
            if (revokeAtAck) offered.child->revoke();
            if (inactive || !custody.beforeAck(offered,s,r,proof,r.ledger+1)) return {};
        }
        if (proof.retiredPrefix) {''')
    owner=once(owner,"        if (!localCancel || !retained || inactive || childCancelled) return {};",
                     "        if ((scalarControl && !localCancel) || !retained || inactive || childCancelled) return {};")
    body=body.split("unsigned stopped=0, newB=")
    need(len(body)==2,"rollback cases marker")
    source='#include "CreatorOwner.h"\n'+body[0]+read(HERE/"test.cpp.in").decode()
    return owner.encode(),source.encode()


def render(engine):
    files=S["overlay"]()
    need(inventory(files)==OVERLAY,"rollback overlay")
    for path,pin in B["PINS"].items():
        if path.suffix in {".cpp",".h"} and path.name not in files:
            files[path.name]=read(path,pin)
    files.update(owner_files())
    files["SmallUnmap.h"]=read(B["REGISTRY"]/"SmallUnmap.h",
        "4231f52efcd8a8cc974725cc24d63c369ae224da9d2e49c797df776fb0e4f905")
    files["OscillaProjectBudget.h"]=read(engine/"include/OscillaProjectBudget.h",W["API"])
    files["ProjectBudget.cpp"]=read(engine/"ProjectBudget.cpp",W["STOCK"])
    files["K32.cpp"]=W["budget"](files["ProjectBudget.cpp"])
    files["GateFixture.inc"],files["test.cpp"]=fixture()
    return files


def test(files):
    with tempfile.TemporaryDirectory(prefix=".cpu-",dir=HERE) as folder:
        d=Path(folder)
        for name,raw in files.items():
            (d/name).write_bytes(raw)
        def run(*args,**kw):
            return subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror","-pedantic",
                                   "-pthread","-I.",*args],cwd=d,timeout=45,
                                  env=dict(os.environ,TMPDIR=folder,CLANG_MODULE_CACHE_PATH=folder+"/cache"),**kw)
        guard="-DOS_PROJECT_CREATOR_OWNER=1"
        rollback="-DOS_PROJECT_CREATOR_ROLLBACK=1"
        for flags in [(guard,),(rollback,)]:
            r=run(*flags,"-x","c++","-fsyntax-only","-",input=b'#include "CreatorOwner.h"\n',capture_output=True)
            need(r.returncode and b"isolated creator rollback" in r.stderr,"unprotected include")
        run("-Dosc_project_budget=osc_project_budget_k32","-c","K32.cpp",check=True)
        run("-include","SmallUnmap.h","-c","PrefixDrain.cpp",check=True)
        run(guard,rollback,"K32.o","PrefixDrain.o","ProjectBudget.cpp","MemoryEnvelope.cpp",
            "AdmissionMetrics.cpp","WidthAdmission.cpp","LiveAdmission.cpp","PrefixRegistry.cpp",
            "PrefixBridge.cpp","CreatorOwner.cpp","test.cpp","-o","check",check=True)
        trial=subprocess.run([d/"check"],cwd=d,timeout=20,capture_output=True)
        need(not trial.returncode and not trial.stderr,"fixture: "+trial.stderr.decode())
        result=json.loads(trial.stdout)
        need(all((d/key).read_bytes()==data for key,data in files.items()),"changed fixture")
        need(result["guarded"]==4 and result["scalar_gap"]==2 and result["quarantined"]>=24 and
             result["live_private_owners"]==0 and result["maximum_private_bytes"]==512*48640,
             "missing cases")
        return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=HERE.parents[1]/"Sources/OscillaEngine")
    p.add_argument("--sources",action="store_true",help="render and hash only")
    a=p.parse_args()
    data=render(a.engine.resolve(strict=True))
    print(json.dumps(dict(creator_rollback=OVERLAY,owner=inventory(owner_files()),fixture=inventory(data),
                          cpu=None if a.sources else test(data),device=False,live_authority=False,
                          release_qualified=False),sort_keys=True))
