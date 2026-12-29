"""Compile only portable 17f588f ledger code and the independent guard."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
R=HERE.parent
BASE=R/"ProjectMemoryEnvelope"
METRICS=R/"ProjectAdmissionMetrics"
PIN={
    BASE/"MemoryEnvelope.cpp":"4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546",
    BASE/"MemoryEnvelope.h":"b1db3c2e9d184b8c75a4e9180bb145b336d65762309a0c8f267baf9975a8320d",
    METRICS/"AdmissionMetrics.cpp":"87318af3a06522a423682a89937e0c9765b6274ef5fd45b6594bf1c015409c6b",
    METRICS/"AdmissionMetrics.h":"4a60b8472d7235d40b2e95a3f5c155cb9772c1d497b3a38b8cd3b78e6b787f6f",
    R/"ProjectSharedKeys/ledger.py":"4c008603371b177cfb8a2edf1bbba84876895b9ab7d4706b01d3424fb16badcc",
    R/"ProjectSharedKeys/stage.py":"5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26",
    R/"ProjectSharedReceiver/stage.py":"79abb2ffbbbfa0b838d33a3f2e2c0e6f420441fe3f1649ac88c5a826223fa1e3",
}
STOCK="42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012"
API="d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98"
PATCHED="fe0736d4becc397eaa6ad3015197029963ffc8136e5e502b7c48a431825fa490"


def require(b,message):
    if not b:
        raise ValueError(message)


def pinned(path,pin):
    require(path.resolve()==path,"linked input")
    data=path.read_bytes()
    require(sha256(data).hexdigest()==pin,"source changed "+path.name)
    return data


def budget(text):
    # Exact ProjectSharedKeys/stage.py budget delta. No other native sources
    # or generated Swift or Metal code are needed by this offline unit.
    text=text.replace(b"2 * (64 + 4 + 4)",b"(64 + 8 + 8 + 64 + 4 + 4)").replace(
        b"Every scale plane stores four bytes per head and row across eight heads.",
        b"Value scales still need the largest alignment of 512 rows for 16 KiB pages.")
    require(sha256(text).hexdigest()==PATCHED,"unexpected K32 budget")
    return text


def cases(ledger):
    code=[]
    for i,cmd in enumerate(ledger["commands"]()):
        _,_,mode,share,priority,trigger,*names=cmd
        alone=ledger["SLOTS"].index(names[0]) if len(names)==1 else -1
        code.append(f"run({i},{share},{priority},{alone},{int(trigger=='contract')},{int(mode=='natural')});")
    # Receiver direct controls have the same geometry as 003-005 in shared
    # keys. Both loaded orderings correspond to 008 with fixed slot IDs.
    for i in range(5):
        code.append(f"run({14+i},{int(i>=3)},{int(i>=3)},{i if i<3 else -1},"
                    f"{int(i>=3)},1,{int(i==4)});")
    return "\n".join(code)


def compile_cpu(engine):
    for path,pin in PIN.items():
        pinned(path,pin)
    h=engine/"include/OscillaProjectBudget.h"
    pinned(h,API)
    raw=pinned(engine/"ProjectBudget.cpp",STOCK)
    ledger=runpy.run_path(str(R/"ProjectSharedKeys/ledger.py"))
    with TemporaryDirectory(dir=HERE,prefix=".cpu-") as tmp:
        d=Path(tmp)
        (d/"Cases.inc").write_text(cases(ledger))
        (d/"K32.cpp").write_bytes(budget(raw))
        opts=["c++","-std=c++17","-pedantic","-Wall","-Wextra","-Werror",
              "-I",h.parent,"-I",BASE,"-I",METRICS,"-I",d]
        env=dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp+"/cache")
        subprocess.run([*opts,"-Dosc_project_budget=osc_project_budget_k32","-c","K32.cpp","-o","K32.o"],
                       cwd=d,env=env,check=True)
        subprocess.run([*opts,engine/"ProjectBudget.cpp","K32.o",BASE/"MemoryEnvelope.cpp",
                        METRICS/"AdmissionMetrics.cpp",HERE/"WidthAdmission.cpp",HERE/"test.cpp",
                        "-o","test"],cwd=d,env=env,check=True)
        lines=subprocess.check_output([d/"test"],cwd=d,text=True,env=env).splitlines()
    return ledger,lines


def expected(ledger,i):
    idx=i if i<14 else (3,4,5,8,8)[i-14]
    cmd=ledger["commands"]()[idx]
    counts=dict(zip(ledger["SLOTS"],(17,31,7),strict=True))
    p=ledger["plan"](idx,[64 if cmd[2]=="forced" else counts[name] for name in cmd[6:]])
    charges=[]
    turns=p["turns"]
    def push(slot,a):
        role=1-slot if i==18 and slot!=2 else slot
        charges.append([i,len(charges),role]+[a[k] for k in (
           "held","candidate","chunk","tail","extra","peak","required","paused","reserve","shared_rows")])
    push(turns[0]["slot"],turns[0]["admission"])
    if len(turns)>1:
        if turns[0]["priority"]:
            push(2,turns[2]["admission"])
        if p["denied"]:
            push(1,p["denied"])
        if p["revoked_after_audit"]:
            push(1,turns[1]["admission"])
        push(1,turns[1]["admission"])
        if not turns[0]["priority"]:
            push(2,turns[2]["admission"])
    return charges,[i,p["retained_rows"],p["active_rows"]]


def verify(ledger,lines):
    fields={"row":[],"held":[],"contrast":[],"fresh":[],"checks":[]}
    for line in lines:
        tag,*ints=line.split()
        fields[tag].append(list(map(int,ints)))
    expected_rows=[]
    for i in range(19):
        charges,held=expected(ledger,i)
        expected_rows.extend(charges)
        require(fields["held"][i]==held,"retained/active mismatch")
    require(len(fields["held"])==19 and fields["row"]==expected_rows,"admission mismatch")
    k=ledger["ROW"]
    g=46080
    limits=[35328*g-1,35328*g,35328*k-1,35328*k]
    require(fields["fresh"]==[[v,35328*g,35328*k] for v in limits],"fallback boundaries")
    held=33792*k
    full=38912*k
    require(fields["contrast"]==[[held,held+5120*g,full]],"wrong naive result")
    require(len(fields["checks"])==1 and fields["checks"][0][0]>100,"missing C++ checks")
    return dict(cpu_only=True,dispatch_authorized=False,measured_memory=False,live_scratch_bound=None,
         assertions=fields["checks"][0][0],shared_commands=14,receiver_commands=5,
         simulated_admissions=len(expected_rows),units="bytes",
         shared_receiver=dict(held_k32=held,naive=held+5120*g,correct_reserve_only=held+2560*(g+k),
                              cap=1800<<20,required_k32=full,required_g64=38912*g),
         fresh_private=dict(g64=35328*g,k32=35328*k),
         replacement=dict(required_g64=41472*g,required_k32=41472*k))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=R.parent/"Sources/OscillaEngine")
    print(json.dumps(verify(*compile_cpu(p.parse_args().engine.resolve(strict=True))),
                     sort_keys=True,indent=2))
