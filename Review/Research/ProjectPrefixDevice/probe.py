"""Two physical lifetime checks. The scoring path only verifies existing files."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import json
import os
import re
import runpy
import subprocess
import time

HERE=Path(__file__).resolve().parent
S=SimpleNamespace(**runpy.run_path(str(HERE/"stage.py")))
check,read,dump,sha=S.check,S.read,S.canonical,S.sha
F=S.module(HERE.parent/"ProjectFollowUpReview/probe.py",
           "7a0a2fc7271729ff7c56cfb27760fb7694577e75e704904ec6109142c104aa3b")
LAYOUTS=("g64","k32")
INPUTS={"g64":"6bef4d8ebaca92c4073325b27da7cbb27b1ffc16ebcc459f2f129984e001624d",
        "k32":"2b281f26df63a61e253bc472274310f836cf738453bd7cf43175a25a12794224"}
LIMIT=30*10**9


def pin(x):
    return type(x) is str and bool(re.fullmatch("[a-f0-9]{64}",x))


def plan(host,built):
    check(set(built)==set(LAYOUTS) and all(pin(built[k]["exe"]) and
          built[k]["source"]==INPUTS[k] and set(built[k])=={"exe","source"} for k in built)
          and built["g64"]["exe"]!=built["k32"]["exe"],"build")
    names=("Run.swift","Harness.h","Harness.mm","stage.py","probe.py")
    return dict(schema=1,purpose="mapping_retirement_only",live_authority=False,model=False,
                host=host,topology=S.PINS,sources={k:sha(read(HERE/k)) for k in names},
                products=S.S.INPUTS_PIN,built=built,planes=240,capacity=512,timeout_ns=LIMIT,
                layouts=list(LAYOUTS),order=["mlx_first","metal_first"])


def expected(layout):
    extent=S.ROWS[layout]*512
    rows=[]
    pending="record 1 0 240 0 240 0 0 0 0"
    released="record 3 1 0 240 0 240 1 1 0"
    for i in range(2):
        rows.extend([f"alias {i} 240 {extent}",pending])
        if i==0:
            rows.extend(["record 1 1 0 240 240 0 0 0 0",f"blit 0 240 {extent}"])
        else:
            rows.extend([f"blit 1 240 {extent}","record 1 0 240 0 0 240 0 0 0"])
        rows.extend([released,f"settled {i} 1"])
    return rows+["loss 0 0 0"]


def verify(frozen,stamp,host,rows):
    check(sha(dump(frozen))==stamp and dump(frozen)==dump(plan(host,frozen["built"])),"registration")
    check(len(rows)==2,"incomplete pair")
    before=None
    swaps=None
    for k,item in zip(LAYOUTS,rows,strict=True):
        check(set(item)=={"layout","binary","start","end","power_checks","pin","lines"} and
              item["layout"]==k and item["binary"]==frozen["built"][k]["exe"] and
              item["pin"]==stamp and item["lines"]==expected(k),"lifetime events")
        a,b=item["start"],item["end"]
        if swaps is None:
            swaps=a["swapouts_pages"]
        check(type(item["power_checks"]) is int and item["power_checks"]>=2,"power samples")
        for v in (a,b):
            check(set(v)=={"power","unix_ns","monotonic_ns","swapouts_pages"} and v["power"]=="AC Power" and
                  type(v["swapouts_pages"]) is int and v["swapouts_pages"]==swaps>=0,"swap or power")
            check(all(type(v[t]) is int and v[t]>0 and (before is None or v[t]>before[t])
                      for t in ("unix_ns","monotonic_ns")),"boundary order")
            before=v
        elapsed=b["monotonic_ns"]-a["monotonic_ns"]
        check(elapsed<=LIMIT and abs(b["unix_ns"]-a["unix_ns"]-elapsed)<100_000_000 and
              elapsed<=item["power_checks"]*10**10,"clock gap")
    return dict(pin=stamp,verified=True,layouts=list(LAYOUTS),orders=2,successful_unmaps=4,
                mlx_finalizers=960,metal_finalizers=960,wrong_generation_refusals=4,
                duplicate_take_refusals=4,checked_bytes_per_api=sum(S.ROWS.values())*512*2,
                no_unclaimed=True,grant_bytes=0,live_authority=False,timing_eligible=False,
                release_qualified=False,model=False)


def load(folder,stamp,host):
    raw=read(folder/"plan.json",stamp)
    frozen=json.loads(raw)
    check(raw==dump(plan(host,frozen["built"])),"plan drift")
    return frozen


def replay(folder,stamp,evidence):
    check(pin(stamp) and pin(evidence) and not folder.is_symlink(),"receipt")
    _,_,host=F.archives()
    check({p.name for p in folder.iterdir()}=={"plan.json","steps.json","seal.sha256"},"payload set")
    check(read(folder/"seal.sha256")== (evidence+"\n").encode(),"seal")
    raw=read(folder/"steps.json",evidence)
    rows=json.loads(raw)
    check(raw==dump(rows),"records changed")
    return dict(verify(load(folder,stamp,host),stamp,host,rows),evidence_sha256=evidence)


def build(slot,host):
    S.S.staged()
    slot.mkdir(mode=0o700)
    (slot/"data").mkdir(mode=0o700)
    both={}
    for layout in LAYOUTS:
        F.locked(host)
        d=slot/layout
        d.mkdir(mode=0o700)
        both[layout]=S.compile_one(d,layout,False)
    F.locked(host)
    frozen=plan(host,both)
    raw=dump(frozen)
    F.exclusive(slot/"data"/"plan.json",raw)
    return dict(pin=sha(raw),built=both)


def measure(slot,stamp,host):
    folder=slot/"data"
    frozen=load(folder,stamp,host)
    def stable():
        F.locked(host)
        S.S.staged()
        for layout in LAYOUTS:
            d=slot/layout
            bundle=S.S.BUNDLES[0]
            check((d/bundle).is_symlink() and (d/bundle).resolve()==S.S.LIB/bundle,"library")
            check(sha(read(d/"prefix-probe"))==frozen["built"][layout]["exe"],"binary")
        load(folder,stamp,host)
    stable()
    F.exclusive(slot/"started",(stamp+"\n").encode())
    rows=[]
    for layout in LAYOUTS:
        stable()
        d=slot/layout
        F.exclusive(d/"attempt",(stamp+"\n").encode())
        env={k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG") if k in os.environ}
        a=F.C.boundary()
        check(a["power"]=="AC Power" and F.P.powered(),"preflight")
        with (d/"stdout").open("xb") as out,(d/"stderr").open("xb") as err:
            child=subprocess.Popen([d/"prefix-probe"],cwd=d,env=env,start_new_session=True,
                                   stdin=subprocess.DEVNULL,stdout=out,stderr=err)
            try:
                checks=F.P.collect(child,ready=lambda:F.P.powered() and
                                   time.monotonic_ns()-a["monotonic_ns"]<=LIMIT,label="prefix trial")
            finally:
                F.P.finish(child)
        b=F.C.boundary()
        lines=read(d/"stdout").decode().splitlines()
        check(lines==expected(layout) and not read(d/"stderr"),"wrapper mismatch")
        check(a["power"]==b["power"]=="AC Power" and
              type(a["swapouts_pages"]) is int and a["swapouts_pages"]==b["swapouts_pages"] and
              b["monotonic_ns"]-a["monotonic_ns"]<=LIMIT,"resource hold")
        rows.append(dict(layout=layout,binary=frozen["built"][layout]["exe"],
                         start=a,end=b,power_checks=checks+1,pin=stamp,lines=lines))
        F.exclusive(d/"completed.json",dump(rows[-1]))
    stable()
    verify(frozen,stamp,host,rows)
    raw=dump(rows)
    proof=sha(raw)
    F.exclusive(folder/"steps.json",raw)
    F.exclusive(folder/"seal.sha256",(proof+"\n").encode())
    return replay(folder,stamp,proof)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","measure","replay"))
    p.add_argument("path")
    p.add_argument("--pin")
    p.add_argument("--evidence")
    args=p.parse_args()
    if args.action=="replay":
        return replay(Path(args.path).absolute(),args.pin,args.evidence)
    check(re.fullmatch("prefix-device-[0-9]{2}",args.path),"bad slot")
    slot=S.ROOT/".build"/args.path
    check(slot.resolve()==slot,"slot alias")
    _,_,host=F.archives()
    F.locked(host)
    if args.action=="build":
        return build(slot,host)
    check(pin(args.pin) and not (slot/"started").exists(),"used slot")
    return measure(slot,args.pin,host)


if __name__=="__main__":
    print(dump(main()).decode(),end="")
