"""Private alias lifetime study. Only build and measure use the coordinator's live host."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
R=HERE.parent
ROOT=R.parent
SOURCE={
    "ProjectPrefixDevice/probe.py":"fbb024dab5ccda52f3fd1ab85234a6dd67eb1fe49593b724f225aea357da7fc9",
    "ProjectPrefixDevice/stage.py":"09ba0ab2eae066bd2a129a83c4714c30a14400c9613cbd218213b6ffb55dfcff",
    "ProjectPrefixJoint/probe.py":"6321e77d704bfd8ee889acb39c2bfa526c4cff7b5230f7f501e5cb040663e4d2",
    "ProjectPrefixJoint/stage.py":"baca2c560e710d612d199c2900554264ad1ed0e971627e0765260db9d9b082cf",
    "ProjectPrivateWitness/Alias.mm":"610dbd01e66cdaa7671f9e7f45b40e87d902ec0075142dfa25d2c391de10a47e",
    "ProjectPrivateWitness/Owner.cpp.in":"4f9316e1b5a4b42658da7000be1bd28122f72de17817cb3025aee86b15a68b10",
    "ProjectPrivateWitness/Private.h.in":"f357ac40f4c412c06c68498ea4d33c77872a2d68bfc56ce2ffcf08c904cafeec",
    "ProjectPrivateWitness/Private.swift.in":"9d2c053b975562e1c4ebdead2728a6b6376067012d04ae6da34506eb8cd802d0",
    "ProjectPrivateWitness/receipt.py":"cf62d0882bf52dfdb0e042718742c76ae0e541368ce6e173cb0a5ac5d7bbf50e",
    "ProjectPrivateWitness/stage.py":"323bd5be2162f91417d005b703ac21b444444ae63a0dbf53098c4b43b32bdedd",
    "ProjectPrivateDrain/probe.py":sha256((HERE/"probe.py").read_bytes()).hexdigest(),
}
INVENTORY={"g64":"fa766d5537c03541bfaee6e0e18b6027f7075a72e73576f1371e120d43f3e420",
           "k32":"f82808064ef4eb25791e9a54d8850452fc9246da9f40e9185cf0d2494b606ab9"}
PRODUCTS="aafc282bfc578fb4819d3030db99b791f5962cd4a83a1b757585f9f63949e194"
CUSTODY="ad49e4418dc5837d0930e611ab1ac44b2b7fdb523169fc514a5b34f8be9e9f20"
APPLE_SOURCE="ffe823dc808dc6c326bdb8993dc9dde278c09acf70a693ca9718a90edcf79610"
LIMIT=60_000_000_000
CAP=4<<30
FLAGS=("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")
PAYLOAD=("layout","order","mode","lines","memory")


def sources():
    for key,pin in SOURCE.items():
        p=R/key
        if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
            raise ValueError("source drift "+key)


sources()
J=SimpleNamespace(**runpy.run_path(str(R/"ProjectPrefixJoint/probe.py")))
P,F,read,check,dump,sha=J.P,J.F,J.read,J.check,J.dump,J.sha
W=J.S.D.module(R/"ProjectPrivateWitness/receipt.py",SOURCE["ProjectPrivateWitness/receipt.py"])
CASES=W.CASES
check((J.LIMIT,J.MAX,J.MEMORY,F.FLAGS,J.S.S.INPUTS_PIN)==
      (LIMIT,CAP,W.MEMORY,FLAGS,PRODUCTS) and W.CAP==CAP,"incompatible guards")


def directory(folder):
    check(folder.is_absolute() and folder.resolve(strict=True)==folder and folder.is_dir(),
          "noncanonical directory")


def archive(folder,pin,evidence):
    directory(folder)
    check(P.pin(pin) and P.pin(evidence) and
          {p.name for p in folder.iterdir()}=={"plan.json","steps.json","seal.sha256"},
          "incomplete or extended payload")
    seal=folder/"seal.sha256"
    check(seal.is_file() and seal.stat().st_size==65 and
          read(seal)==(evidence+"\n").encode("ascii"),"seal")
    for key,value in (("plan.json",pin),("steps.json",evidence)):
        p=folder/key
        check(p.is_file() and p.stat().st_size<128*1024,"artifact type or size")
        read(p,value)


def prerequisite(device,device_pin,device_evidence,joint,joint_pin,joint_evidence):
    """External catalog references for each parent, never a child-selected path."""
    sources()
    archive(device,device_pin,device_evidence)
    archive(joint,joint_pin,joint_evidence)
    check(device!=joint and len({device_pin,device_evidence,joint_pin,joint_evidence})==4,"duplicate parent")
    base=P.replay(device,device_pin,device_evidence)
    full=J.replay(joint,joint_pin,joint_evidence,device,device_pin,device_evidence)
    for result,pin,evidence in ((base,device_pin,device_evidence),(full,joint_pin,joint_evidence)):
        check(result["verified"] is result["no_unclaimed"] is True and
              result["pin"]==pin and result["evidence_sha256"]==evidence and
              result["successful_unmaps"]==4 and result["grant_bytes"]==0 and
              result["mlx_finalizers"]==result["metal_finalizers"]==960 and
              result["live_authority"] is result["release_qualified"] is
              result["timing_eligible"] is result["model"] is False,"parent proof")
    check(full["parent_pin"]==device_pin and full["parent_evidence"]==device_evidence and
          full["registry_takes"]==full["unpublished_aborts"]==full["withheld_acks"]==
          full["synthetic_acks"]==full["attempts"]==4 and full["blits"]==960,"joint provenance")
    a=json.loads(read(device/"plan.json",device_pin))
    b=json.loads(read(joint/"plan.json",joint_pin))
    host=a["host"]
    check(host["cpu"]=="Apple M5 Pro" and a["products"]==b["products"]==PRODUCTS,"parent hardware")
    def link(folder,pin,evidence,registration):
        end=json.loads(read(folder/"steps.json",evidence))[-1]["end"]["unix_ns"]
        return dict(pin=pin,evidence=evidence,completed_unix_ns=end,built=registration["built"])
    small=link(device,device_pin,device_evidence,a)
    large=link(joint,joint_pin,joint_evidence,b)
    check(dump(b["parent"])==dump(dict(small,host=host)) and
          0<small["completed_unix_ns"]<large["completed_unix_ns"]<2**63,"parent binding")
    return dict(device=small,joint=large,host=host)


def plan(prior,built):
    sources()
    check(type(built) is dict and set(built)==set(INVENTORY),"binary pair")
    hashes={v["exe"] for key in ("device","joint") for v in prior[key]["built"].values()}
    check(len(hashes)==4,"reused parent binaries")
    for layout,entry in built.items():
        check(type(entry) is dict and set(entry)=={"source","exe"} and
              entry["source"]==INVENTORY[layout] and P.pin(entry["exe"]) and
              entry["exe"] not in hashes,"wrong or reused binary")
        hashes.add(entry["exe"])
    return dict(schema=1,purpose="synthetic_private_custody_during_creator_cancellation",
                **prior,sources=SOURCE.copy(),inventory=INVENTORY.copy(),products=PRODUCTS,
                custody=CUSTODY,apple_source=APPLE_SOURCE,built=built,
                cases=[list(case) for case in CASES],timeout_ns=LIMIT,exclusive_memory_bytes=CAP,
                executable="private-witness",flags=[*FLAGS,"OS_PRIVATE_WITNESS"],
                row_bytes=W.ROWS.copy(),ceiling_kv_bytes=2560<<20,
                public=dict(active=30660,pitch=30720,tail_reserve=2560),
                private=dict(prompt=160,limit=64,predictions=7,active=166,pitch=512,planes=240),
                mutation=dict(plane=239,head=7,row=165,bytes=4,value=255),
                grant_bytes=0,model=False,live_authority=False,release_qualified=False,timing_eligible=False)


def load(folder,pin,prior):
    directory(folder)
    check(P.pin(pin),"external registration")
    raw=read(folder/"plan.json",pin)
    frozen=json.loads(raw)
    check(raw==dump(plan(prior,frozen["built"])),"plan drift")
    return frozen


def wire(payload):
    m=payload["memory"]
    return ("\n".join(payload["lines"])+"\nmemory "+
            " ".join(str(m[k]) for k in W.MEMORY[:3])+"\n").encode("ascii")


def clock(x,previous,swapouts,after):
    check(type(x) is dict and set(x)=={"power","swapouts_pages","unix_ns","monotonic_ns"} and
          x["power"]=="AC Power" and type(x["swapouts_pages"]) is int and
          0<=x["swapouts_pages"]<2**63 and (swapouts is None or x["swapouts_pages"]==swapouts),
          "power or swap change")
    check(all(type(x[t]) is int and 0<x[t]<2**63 and (previous is None or x[t]>previous[t])
              for t in ("unix_ns","monotonic_ns")) and x["unix_ns"]>after,"clock order or prior")


def verify(frozen,pin,prior,rows,*,complete=True):
    check(sha(dump(frozen))==pin and dump(frozen)==dump(plan(prior,frozen["built"])),"registration")
    check(type(rows) is list and 1<=len(rows)<=len(CASES) and
          (not complete or len(rows)==len(CASES)),"incomplete attempts")
    payloads=[]
    previous=swaps=None
    for i,item in enumerate(rows):
        k,order,mode=CASES[i]
        check(type(item) is dict and set(item)==set(PAYLOAD)|{
            "index","binary","pin","stdout_sha256","start","end","power_checks"} and
            type(item["index"]) is int and item["index"]==i and item["pin"]==pin and
            (item["layout"],item["order"],item["mode"])==CASES[i] and
            item["binary"]==frozen["built"][k]["exe"],"wrong attempt")
        a,b=item["start"],item["end"]
        for x in (a,b):
            clock(x,previous,swaps,prior["joint"]["completed_unix_ns"])
            previous,swaps=x,x["swapouts_pages"]
        checks=item["power_checks"]
        elapsed=b["monotonic_ns"]-a["monotonic_ns"]
        check(type(checks) is int and 2<=checks<=64 and elapsed<=LIMIT and
              elapsed<=(checks-1)*10**10 and
              abs(b["unix_ns"]-a["unix_ns"]-elapsed)<100_000_000,"child clock or AC check gap")
        payload={key:item[key] for key in PAYLOAD}
        W.check_memory(payload["memory"])
        check(payload["lines"]==W.expected(k,order,mode) and sha(wire(payload))==item["stdout_sha256"],
              "native receipt or raw stdout drift")
        payloads.append(payload)
    if not complete:
        return None
    result=W.verify(payloads)
    check(result["grant_bytes"]==0 and result["allocator_release_proven"] is False and
          result["mutation_vetoes"]==2 and result["retained_detaches"]==4,"private proof")
    return dict(result,verified=True,pin=pin,device_pin=prior["device"]["pin"],
                device_evidence=prior["device"]["evidence"],joint_pin=prior["joint"]["pin"],
                joint_evidence=prior["joint"]["evidence"],outstanding_rows={"retain":512,"mutate":33792})


def replay(folder,pin,evidence,device,device_pin,device_evidence,joint,joint_pin,joint_evidence):
    prior=prerequisite(device,device_pin,device_evidence,joint,joint_pin,joint_evidence)
    archive(folder,pin,evidence)
    raw=read(folder/"steps.json",evidence)
    rows=json.loads(raw)
    check(raw==dump(rows),"noncanonical rows")
    return dict(verify(load(folder,pin,prior),pin,prior,rows),evidence_sha256=evidence)


def stage():
    sources()
    s=J.S.D.module(R/"ProjectPrivateWitness/stage.py",SOURCE["ProjectPrivateWitness/stage.py"])
    check(s.SOURCES==INVENTORY and s.CUSTODY==CUSTODY and s.APPLE_SOURCE==APPLE_SOURCE and
          s.S.INPUTS_PIN==PRODUCTS and s.ROOT==ROOT,"stage identity")
    return s


def lock(host):
    check(all(os.getenv(key)=="1" for key in FLAGS),"exclusive flags missing")
    F.locked(host)


def private_dir(path):
    directory(path)
    st=path.stat()
    check(st.st_uid==os.getuid() and st.st_mode&0o077==0,"private workspace required")


def inventory(s,slot,built):
    """Bookend each attempt with the exact source, executable and Release inventory."""
    s.products()
    for layout,pin in INVENTORY.items():
        files=s.render(ROOT.parent/"project-combined",layout)
        check(s.D.inputs(files)==pin and built[layout]["source"]==pin,"dry source inventory")
        d=slot/layout
        private_dir(d)
        check(all(read(d/name)==value for name,value in files.items()),"changed staged unit")
        modules=('module Witness { header "Harness.h" export * }\n'
                 f'module _NumericsShims {{ header "{s.S.HEADERS["_NumericsShims"]}" export * }}\n')
        check(read(d/"module.modulemap")==modules.encode(),"changed module map")
        bundle=s.S.BUNDLES[0]
        check((d/bundle).is_symlink() and (d/bundle).resolve(strict=True)==s.S.LIB/bundle,
              "bundle target")
        exe=d/"private-witness"
        check(exe.stat().st_nlink==1 and os.access(exe,os.X_OK) and
              sha(read(exe))==built[layout]["exe"],"binary drift")


def marker(index,case,pin,binary,start):
    return dump(dict(index=index,case=case,pin=pin,start=start,binary=binary))


def attempt(directory,index,case,pin,binary,start):
    layout,order,mode=case
    where=directory/"private"/f"{index:02d}"
    F.exclusive(where.with_suffix(".attempt"),marker(index,case,pin,binary,start))
    env={k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG",*FLAGS) if k in os.environ}
    env["OS_PRIVATE_WITNESS"]="1"
    d=directory/layout
    with where.with_suffix(".stdout").open("xb") as out, where.with_suffix(".stderr").open("xb") as err:
        child=subprocess.Popen([d/"private-witness",order,mode],cwd=d,env=env,stdin=subprocess.DEVNULL,
                               stdout=out,stderr=err,start_new_session=True)
        try:
            peak,count=J.watch(child,start["monotonic_ns"])
        finally:
            F.P.finish(child)
        end=F.C.boundary()
        check(not err.tell() and 0<out.tell()<4096,"child output")
    raw=read(where.with_suffix(".stdout"))
    check(read(where.with_suffix(".stderr"))==b"","child diagnostics")
    lines,memory=W.parse_stdout(layout,order,mode,raw,peak)
    return dict(layout=layout,order=order,mode=mode,index=index,pin=pin,binary=binary,
                lines=lines,memory=memory,start=start,end=end,power_checks=count,stdout_sha256=sha(raw))


def guard(slot,prior,dependency):
    private_dir(slot)
    private_dir(slot/"private")
    private_dir(slot/"data")
    lock(prior["host"])
    check(dump(prior)==dump(prerequisite(*dependency)),"changed parent")


def stopped(slot,phase,index,finished,pin):
    # No child bytes or local paths go into the status. The attempt and its
    # raw captures stay private even when no valid child receipt was emitted.
    F.exclusive(slot/"stopped.json",dump(dict(schema=1,phase=phase,index=index,completed=finished,
                pin=pin,verified=False,grant_bytes=0,resumable=False,release_qualified=False)))


def build(slot,dependency):
    prior=prerequisite(*dependency)
    lock(prior["host"])
    s=stage()
    check(slot.resolve()==slot,"aliased slot")
    slot.mkdir(mode=0o700)
    built={}
    try:
        (slot/"data").mkdir(mode=0o700)
        (slot/"private").mkdir(mode=0o700)
        for k in INVENTORY:
            guard(slot,prior,dependency)
            d=slot/k
            d.mkdir(mode=0o700)
            built[k]=s.compile_one(d,k,typecheck=False)
        inventory(s,slot,built)
        guard(slot,prior,dependency)
        raw=dump(plan(prior,built))
        F.exclusive(slot/"data"/"plan.json",raw)
    except BaseException:
        stopped(slot,"build",None,0,None)
        raise
    return dict(pin=sha(raw),built=built)


def measure(slot,pin,dependency):
    prior=prerequisite(*dependency)
    private_dir(slot)
    folder=slot/"data"
    private_dir(folder)
    private_dir(slot/"private")
    check({p.name for p in slot.iterdir()}=={"data","private",*INVENTORY} and
          {p.name for p in folder.iterdir()}=={"plan.json"} and
          not any((slot/"private").iterdir()),"nonfresh slot")
    frozen=load(folder,pin,prior)
    lock(prior["host"])
    s=stage()
    rows=[]
    phase,index="preflight",None
    F.exclusive(slot/"started",(pin+"\n").encode())
    try:
        for current in range(len(CASES)+1):
            index=current if current<len(CASES) else None
            phase="inventory"
            guard(slot,prior,dependency)
            inventory(s,slot,frozen["built"])
            check(read(slot/"started")== (pin+"\n").encode() and
                  dump(load(folder,pin,prior))==dump(frozen),"used marker or registration")
            lock(prior["host"])
            if index is None:
                break
            phase="preflight"
            case=CASES[index]
            start=F.C.boundary()
            prev=rows[-1]["end"] if rows else None
            clock(start,prev,prev["swapouts_pages"] if prev else None,prior["joint"]["completed_unix_ns"])
            check(F.P.powered(),"preflight power")
            phase="child"
            row=attempt(slot,index,case,pin,frozen["built"][case[0]]["exe"],start)
            phase="receipt"
            verify(frozen,pin,prior,rows+[row],complete=False)
            F.exclusive(slot/"private"/f"{index:02d}.completed.json",dump(row))
            rows.append(row)
        phase,index="seal",None
        result=verify(frozen,pin,prior,rows)
        names={f"{i:02d}."+suffix for i in range(len(rows)) for suffix in
               ("attempt","stdout","stderr","completed.json")}
        check({p.name for p in (slot/"private").iterdir()}==names,"incomplete or extra private files")
        for i,row in enumerate(rows):
            where=slot/"private"/f"{i:02d}"
            check(read(where.with_suffix(".attempt"))==marker(i,CASES[i],pin,row["binary"],row["start"]) and
                  read(where.with_suffix(".completed.json"))==dump(row) and
                  read(where.with_suffix(".stdout"))==wire(row) and not read(where.with_suffix(".stderr")),
                  "capture drift")
        check({p.name for p in folder.iterdir()}=={"plan.json"},"extra output")
        raw=dump(rows)
        evidence=sha(raw)
        F.exclusive(folder/"steps.json",raw)
        check(read(folder/"steps.json",evidence)==raw,"staged evidence")
        guard(slot,prior,dependency)
        load(folder,pin,prior)
        check(read(slot/"started")== (pin+"\n").encode() and read(folder/"steps.json")==raw,
              "final marker or records changed")
        F.exclusive(folder/"seal.sha256",(evidence+"\n").encode())
    except BaseException:
        stopped(slot,phase,index,len(rows),pin)
        raise
    return dict(result,evidence_sha256=evidence)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["build","measure","replay"])
    parser.add_argument("path")
    parser.add_argument("--pin")
    parser.add_argument("--evidence")
    for parent in ("device","joint"):
        parser.add_argument("--"+parent,type=Path,required=True)
        parser.add_argument("--"+parent+"-pin",required=True)
        parser.add_argument("--"+parent+"-evidence",required=True)
    args=parser.parse_args()
    deps=(args.device.absolute(),args.device_pin,args.device_evidence,
          args.joint.absolute(),args.joint_pin,args.joint_evidence)
    if args.action=="replay":
        return replay(Path(args.path).absolute(),args.pin,args.evidence,*deps)
    check(re.fullmatch("private-drain-[0-9]{2}",args.path) and args.evidence is None,"slot or evidence")
    slot=ROOT/".build"/args.path
    check(slot.resolve()==slot,"slot alias")
    if args.action=="build":
        check(args.pin is None,"unexpected registration")
        return build(slot,deps)
    def stop(*_):
        raise RuntimeError("interrupted, keep all partial files")
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    return measure(slot,args.pin,deps)


if __name__=="__main__":
    print(dump(main()).decode(),end="")
