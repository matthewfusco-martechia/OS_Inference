"""Exercise the pinned native project planner with restored and held state, using a CPU only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
R = HERE.parent
ROOT = R.parent
MIB = 1<<20
NORMAL = 2560*MIB
RESERVE = 2560*46080
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
ENGINE = "Sources/OscillaEngine"
PIN = {
    "ProjectMemoryEnvelope/MemoryEnvelope.cpp":"4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546",
    "ProjectMemoryEnvelope/MemoryEnvelope.h":"b1db3c2e9d184b8c75a4e9180bb145b336d65762309a0c8f267baf9975a8320d",
    "ProjectAdmissionMetrics/AdmissionMetrics.cpp":"87318af3a06522a423682a89937e0c9765b6274ef5fd45b6594bf1c015409c6b",
    "ProjectAdmissionMetrics/AdmissionMetrics.h":"4a60b8472d7235d40b2e95a3f5c155cb9772c1d497b3a38b8cd3b78e6b787f6f",
    "ProjectAdaptiveDispatch/Policy.cpp":"6ac35d2fb0051d042394a67137eb9a44b98f7e0af00c808ba9ed2ca0d5710bc7",
    "ProjectAdaptiveDispatch/Policy.h":"f3cbdb83e883d8b0d33008d91e828c4ef7d7609c44ee073cdbd4d8b60a787a8e",
    "ProjectRouteEvidence/Evidence.h":"28520f8f2b04b149c90ed10c53a32b9b552c69bfc36c4483b8e4984db4de11c6",
    "ProjectRestoreBudget/budget.py":"35e454ab3be6919a3317c04d55becafe0fc8628cec4f92002961b9fe9055bc8f",
}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def source(path,pin):
    data = path.read_bytes()
    require(path.resolve()==path and sha256(data).hexdigest()==pin,"different dependency "+path.name)
    return data.decode()


def hooks(prefix,engine):
    def section(text,start,end):
        require(text.count(start)==1,"ambiguous native helper")
        begin = text.index(start)
        return text[begin:text.index(end,begin)+len(end)]
    prelude = prefix[prefix.index("    size_t complete() const"):prefix.index("    unsigned char *row(")]
    # The target methods read only these fields. No engine object is constructed.
    return """#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
constexpr size_t layers = 40;
struct OscModel {
    struct { struct { size_t context=131072; } config; } weights;
    bool projectPrepared=true, projectDecoding=false;
};
struct Prefix {
    bool sealed=true;
    uint32_t width=0;
    size_t loaded=0;
    std::vector<uint32_t> tokens;
    std::string scope="one";
""" + prelude + \
        section(prefix,"    size_t match(","\n    }") + "\n};\n" + \
        section(engine,"bool osc_project_admit_chat(","\n}") + "\n"


def native(engine,siblings):
    for k,v in PIN.items():
        source(R/k,v)
    model = runpy.run_path(str(R/"ProjectRestoreBudget/budget.py"))
    units = {name:source(engine/name,pin) for name,pin in model["ENGINE"].items()}
    header = hooks(units["ProjectPrefix.cpp"],units["Engine.cpp"])
    if siblings:
        old,warm = (p.resolve(strict=True) for p in siblings)
        source(old/KIT,"673ebf8add472360f920510c79bb5da7e217a1a1b4723b42c3d3b856be77d92c")
        source(warm/KIT,"e86b7750198e8a548bb27a936e2731cab45788a74b876578aabe10014e7d4345")
        source(warm/"Research/ProjectSession/LiveInbox.swift",
               "81e0560d6be96b0061e7724fcaa4887f0d7745a115edbf494d40751938faec5d")
        for name,pin in model["ENGINE"].items():
            source(old/ENGINE/name,pin)
            if "Budget" in name:
                source(warm/ENGINE/name,pin)
        require(header==hooks((warm/ENGINE/"ProjectPrefix.cpp").read_text(),
                              (warm/ENGINE/"Engine.cpp").read_text()),"warm boundary differs")
    with tempfile.TemporaryDirectory(dir=HERE,prefix=".cpu-") as tmp:
        binary = Path(tmp)/"trial"
        (Path(tmp)/"AdmissionHooks.h").write_text(header)
        env = dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp+"/cache")
        cmd = ["c++","-std=c++17","-Wall","-Wextra","-Werror","-pedantic","-I",tmp,"-I",engine/"include"]
        for folder in ("ProjectMemoryEnvelope","ProjectAdmissionMetrics","ProjectAdaptiveDispatch","ProjectRouteEvidence"):
            cmd.extend(["-I",R/folder])
        cmd.extend([engine/"ProjectBudget.cpp",*(R/k for k in PIN if k.endswith(".cpp")),
                    HERE/"trial.cpp","-o",binary])
        subprocess.run(cmd,env=env,check=True)
        lines = subprocess.check_output([binary],text=True,env=env).splitlines()
    return model,lines


def compare(model,lines):
    rows = []
    for line in lines:
        n,edited,fit,hit,mapping,restore,a,b,during,replace,miss,minimum,wrong = map(int,line.split())
        require(n in (8192,32704) and edited in (0,1) and fit in (0,1),"unknown shape")
        _,cap,midpoint = model["geometry"](n)
        require(hit==(midpoint if edited else cap),"wrong active match")
        if edited:
            ref = model["ledger"](n,bool(fit))
            roles = ref["minimum_ceiling_bytes"]
            threshold = ref["min_next_matching_rows"]["max"]
            require([mapping,restore,a,b,miss,minimum]==[ref["public_bytes"],roles["map_only"],
                    roles["turn_or_max_interruption"],roles["next_match_max"],roles["next_miss_max"],
                    -1 if threshold is None else threshold],
                    "disagreement with the pinned midpoint arithmetic")
            require(replace==b+ref["private_bytes"],"old slot forgotten")
        else:
            public = (270 if n==8192 else 1350)*MIB
            require([mapping,restore,a,b,replace]==[public,public+RESERVE,public+2*RESERVE,
                    public+4*RESERVE,public+5*RESERVE],"full restore regression")
        if edited and not fit:
            require(wrong==model["ledger"](n,True)["minimum_ceiling_bytes"]["next_match_max"]
                    and wrong<b,"sealed extent and pitch must be distinguished")
        else:
            require(wrong==0,"unexpected unsealed input")
        require(during==b and a<=NORMAL and b<=(6<<30),"renewed reservation mismatch")
        rows.append(dict(n=n,case="edit_at" if edited else "baseline",fit=bool(fit),
                    sealed_rows=hit,held_mapping_bytes=mapping,
                    restore_bytes=restore,a_with_max_chat_bytes=a,b_with_reserve_bytes=b,
                    b_under_2560=b<=NORMAL,b_no_hit_bytes=miss,
                    held_after_b_under_2560_bytes=b-RESERVE if b<=NORMAL else None,
                    rejected_unsealed_cap_counterexample_bytes=wrong or None,
                    minimum_b_match_under_2560=None if minimum<0 else minimum,
                    continuation_limit_bytes=NORMAL if b<=NORMAL else 6<<30,
                    replace_chat_during_b_bytes=during,replace_background_bytes=replace,
                    replace_background_under_2560=(replace<=NORMAL if b<=NORMAL else None)))
    require([(r["n"],r["case"],r["fit"]) for r in rows]==[
            (n,c,f) for n in (8192,32704) for c in ("baseline","edit_at") for f in (False,True)],
            "missing or reordered panel")
    return dict(schema=1,kind="cpu_native_admission",model_loaded=False,authorized=False,
                kv_limit_bytes=NORMAL,chat_reserve_bytes=RESERVE,device_bound_bytes=None,rows=rows)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,default=ROOT/ENGINE)
    parser.add_argument("--readers",type=Path,nargs=2,metavar=("V9","WARM"))
    args=parser.parse_args()
    report=compare(*native(args.engine.resolve(strict=True),args.readers))
    print(json.dumps(report,sort_keys=True,indent=2))
