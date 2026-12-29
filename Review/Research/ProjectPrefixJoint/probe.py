"""Four serial single-owner attempts after the externally pinned device pair."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
S = SimpleNamespace(**runpy.run_path(str(HERE/"stage.py")))
P = S.D.module(S.R/"ProjectPrefixDevice/probe.py",S.PARENTS["ProjectPrefixDevice/probe.py"])
F, check, read, sha, dump = P.F, S.check, S.read, S.sha, S.dump
LIMIT = 60*10**9
MAX = 4 << 30  # every indicator must stay strictly below this
PITCH, ACTIVE = 30720, 30660
CASES = [(k,o) for k in ("g64","k32") for o in ("mlx_first","metal_first")]
NAMES = ("stage.py","probe.py","Harness.h","Joint.cpp","Copy.mm.in","Verify.swift.in")
MEMORY = ("task_resident_peak","task_footprint_peak","metal_max_observed","wait4_peak_rss")


def prerequisite(parent,pin,evidence):
    proof = P.replay(parent,pin,evidence)
    check(proof["verified"] is True and proof["successful_unmaps"]==4 and
          proof["mlx_finalizers"]==proof["metal_finalizers"]==960 and
          proof["checked_bytes_per_api"]==96993280 and proof["no_unclaimed"] is True and
          proof["model"] is proof["live_authority"] is proof["release_qualified"] is False and
          proof["grant_bytes"]==0 and proof["pin"]==pin and proof["evidence_sha256"]==evidence,
          "device prerequisite")
    # Check chronology only against wall time, as the machine can reboot.
    end = json.loads(read(parent/"steps.json",evidence))[-1]["end"]["unix_ns"]
    fields = json.loads(read(parent/"plan.json",pin))
    check(fields["host"]["cpu"]=="Apple M5 Pro" and S.DEVICE==P.INPUTS,"parent profile")
    return {"pin":pin,"evidence":evidence,"completed_unix_ns":end,
            "host":fields["host"],"built":fields["built"]}


def plan(prior,built):
    check(type(built) is dict and set(built)==set(S.SOURCES),"binary pair")
    binaries = [item["exe"] for item in prior["built"].values()]
    for k,v in built.items():
        check(set(v)=={"source","exe"} and P.pin(v["exe"]) and v["source"]==S.SOURCES[k]
              and v["exe"] not in binaries,"interchangeable binaries")
        binaries.append(v["exe"])
    return dict(schema=1,purpose="one_unpublished_mapping_per_process",parent=prior,
                sources={name:sha(read(HERE/name)) for name in NAMES},prerequisites=S.PARENTS,
                bridge=S.BRIDGE,device=S.DEVICE,products=S.S.INPUTS_PIN,built=built,
                cases=[list(c) for c in CASES],timeout_ns=LIMIT,exclusive_memory_bytes=MAX,
                planes=240,chunks=15,span=2044,active=ACTIVE,pitch=PITCH,
                blit_capacity_bytes=15 << 20,live_authority=False,model=False)


def expected(layout,order):
    check((layout,order) in CASES,"unregistered attempt")
    row = S.D.ROWS[layout]
    extent = row*PITCH
    tail = row*2560
    gate = extent+tail
    before = gate+row*(32768+2560)
    after = before-extent
    poll = f"bridge 3 {gate} 0 {tail} {before} 1"
    blit = f"blit 240 {extent}"
    steps = [f"alias 240 {row*ACTIVE} {extent}","abort 600 2044 30660 30720",
             "record 1 0 240 0 240 0 0 0 0",poll,"stale 1"]
    if order=="mlx_first":
        steps += ["record 1 1 0 240 240 0 0 0 0",poll,blit]
    else:
        steps += [blit,"record 1 0 240 0 0 240 0 0 0",poll]
    return steps+["record 3 1 0 240 0 240 1 1 0",poll,
                  f"bridge 4 {gate} {extent} {tail} {after} 0","duplicate 1",
                  "record 4 1 0 240 0 240 1 1 1",f"bridge 4 {gate} 0 {tail} {after} 0",
                  "bridge 1 0 0 0 0 0","closed 2 1 0","loss 0 0 0"]


def validate_memory(values):
    check(type(values) is dict and set(values)==set(MEMORY) and
          all(type(x) is int and 0<x<MAX for x in values.values()) and
          values["metal_max_observed"]>=15<<20,"memory indicators")


def parse_stdout(layout,order,raw,peak):
    prefix = ("\n".join(expected(layout,order))+"\n").encode()
    check(len(raw)<1500 and raw.startswith(prefix),"ordered native events")
    m = re.fullmatch(rb"memory ([1-9][0-9]{0,9}) ([1-9][0-9]{0,9}) ([1-9][0-9]{0,9})\n",
                     raw[len(prefix):])
    check(m is not None,"memory line")
    metrics = dict(zip(MEMORY,[*map(int,m.groups()),peak],strict=True))
    validate_memory(metrics)
    return raw[:len(prefix)].decode("ascii").splitlines(), metrics


def verify(frozen,pin,prior,rows,*,complete=True):
    check(sha(dump(frozen))==pin and dump(frozen)==dump(plan(prior,frozen["built"])),"registration")
    check(type(rows) is list and 1<=len(rows)<=4 and (not complete or len(rows)==4),"attempt count")
    previous = None
    swaps = None
    for (layout,order),item in zip(CASES[:len(rows)],rows,strict=True):
        check(set(item)=={"layout","order","binary","start","end","power_checks","pin","lines","memory"}
              and item["layout"]==layout and item["order"]==order and item["pin"]==pin and
              item["binary"]==frozen["built"][layout]["exe"] and item["lines"]==expected(layout,order),
              "transition trace")
        validate_memory(item["memory"])
        a,b = item["start"],item["end"]
        check(type(item["power_checks"]) is int and 2<=item["power_checks"]<=64,"AC observations")
        if swaps is None:
            swaps = a["swapouts_pages"]
        for x in (a,b):
            check(set(x)=={"power","swapouts_pages","monotonic_ns","unix_ns"} and x["power"]=="AC Power"
                  and type(x["swapouts_pages"]) is int and x["swapouts_pages"]==swaps>=0,"power or swap")
            check(all(type(x[t]) is int and 0<x[t]<2**63 and (previous is None or x[t]>previous[t])
                      for t in ("unix_ns","monotonic_ns")) and
                  x["unix_ns"]>prior["completed_unix_ns"],"order or prior")
            previous = x
        elapsed = b["monotonic_ns"]-a["monotonic_ns"]
        check(elapsed<=LIMIT and abs(b["unix_ns"]-a["unix_ns"]-elapsed)<100_000_000 and
              elapsed<=item["power_checks"]*10**10,"clock hold")
    if not complete:
        return None
    return dict(pin=pin,parent_pin=prior["pin"],parent_evidence=prior["evidence"],verified=True,
                attempts=4,unpublished_aborts=4,successful_unmaps=4,registry_takes=4,
                stale_cursor_refusals=4,duplicate_cursor_refusals=4,withheld_acks=4,synthetic_acks=4,
                mlx_finalizers=960,metal_finalizers=960,blits=960,no_unclaimed=True,
                active_bytes_per_api=sum(ACTIVE*S.D.ROWS[k] for k,_ in CASES),
                checked_bytes_per_api=sum(PITCH*S.D.ROWS[k] for k,_ in CASES),
                max_observed_bytes={k:max(r["memory"][k] for r in rows) for k in MEMORY},
                grant_bytes=0,live_authority=False,model=False,timing_eligible=False,release_qualified=False)


def load(folder,pin,prior):
    check(P.pin(pin),"external registration")
    raw = read(folder/"plan.json",pin)
    frozen = json.loads(raw)
    check(raw==dump(plan(prior,frozen["built"])),"plan drift")
    return frozen


def replay(folder,pin,evidence,parent,parent_pin,parent_evidence):
    prior = prerequisite(parent,parent_pin,parent_evidence)
    check(P.pin(evidence) and folder.resolve()==folder and
          {p.name for p in folder.iterdir()}=={"plan.json","steps.json","seal.sha256"},"payload")
    check(read(folder/"seal.sha256")== (evidence+"\n").encode(),"seal")
    raw = read(folder/"steps.json",evidence)
    rows = json.loads(raw)
    check(raw==dump(rows),"noncanonical evidence")
    return dict(verify(load(folder,pin,prior),pin,prior,rows),evidence_sha256=evidence)


def build(slot,dependency):
    prior = prerequisite(*dependency)
    F.locked(prior["host"])
    S.products()
    built = {}
    slot.mkdir(mode=0o700)
    (slot/"data").mkdir(mode=0o700)
    for layout in S.SOURCES:
        F.locked(prior["host"])
        d = slot/layout
        d.mkdir(mode=0o700)
        built[layout] = S.compile_one(d,layout,typecheck=False)
    S.products()
    F.locked(prior["host"])
    check(prior==prerequisite(*dependency),"prerequisite changed")
    raw = dump(plan(prior,built))
    F.exclusive(slot/"data"/"plan.json",raw)
    return {"pin":sha(raw),"built":built}


def watch(child,start):
    # Darwin wait4 returns the individual child's lifetime RSS high water in
    # bytes. Avoid Popen.poll until that receipt has been collected.
    count = 1
    checked = start
    while True:
        pid,status,usage = os.wait4(child.pid,os.WNOHANG)
        if pid:
            child.returncode = os.waitstatus_to_exitcode(status)
            check(child.returncode==0,"child failed")
        now = time.monotonic_ns()
        check(0<=now-start<=LIMIT and 0<=now-checked<10**10,"child deadline")
        if pid or now-checked>=2_000_000_000:
            check(F.P.powered(),"external power lost")
            count += 1
            checked = now
        if pid:
            return int(usage.ru_maxrss), count
        time.sleep(.05)


def measure(slot,pin,dependency):
    prior = prerequisite(*dependency)
    folder = slot/"data"
    frozen = load(folder,pin,prior)
    def stable():
        F.locked(prior["host"])
        S.products()
        check(prior==prerequisite(*dependency),"prior drift")
        for layout in S.SOURCES:
            d = slot/layout
            bundle = S.S.BUNDLES[0]
            check((d/bundle).is_symlink() and (d/bundle).resolve()==S.S.LIB/bundle,"runtime bundle")
            check(sha(read(d/"prefix-joint"))==frozen["built"][layout]["exe"],"binary drift")
        load(folder,pin,prior)
    stable()
    F.exclusive(slot/"started",(pin+"\n").encode())
    rows = []
    for layout,order in CASES:
        stable()
        d = slot/layout
        exe = d/"prefix-joint"
        prefix = d/order
        a = F.C.boundary()
        check(a["power"]=="AC Power" and type(a["swapouts_pages"]) is int and a["swapouts_pages"]>=0
              and a["unix_ns"]>prior["completed_unix_ns"] and F.P.powered(),"preflight")
        if rows:
            check(a["swapouts_pages"]==rows[-1]["end"]["swapouts_pages"],"interprocess swap")
        F.exclusive(prefix.with_suffix(".attempt"),(pin+"\n").encode())
        env = {k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG",*F.FLAGS) if k in os.environ}
        env["OS_PREFIX_JOINT"] = "1"
        with prefix.with_suffix(".stdout").open("xb") as out, prefix.with_suffix(".stderr").open("xb") as err:
            child = subprocess.Popen([exe,order],cwd=d,env=env,stdin=subprocess.DEVNULL,
                                     stdout=out,stderr=err,start_new_session=True)
            try:
                peak,checks = watch(child,a["monotonic_ns"])
            finally:
                F.P.finish(child)
        b = F.C.boundary()
        check(not read(prefix.with_suffix(".stderr")),"child diagnostics")
        lines,memory = parse_stdout(layout,order,read(prefix.with_suffix(".stdout")),peak)
        rows.append(dict(layout=layout,order=order,binary=frozen["built"][layout]["exe"],pin=pin,
                         start=a,end=b,power_checks=checks,lines=lines,memory=memory))
        verify(frozen,pin,prior,rows,complete=False)
        F.exclusive(prefix.with_suffix(".completed.json"),dump(rows[-1]))
    stable()
    verify(frozen,pin,prior,rows)
    raw = dump(rows)
    evidence = sha(raw)
    F.exclusive(folder/"steps.json",raw)
    F.exclusive(folder/"seal.sha256",(evidence+"\n").encode())
    return replay(folder,pin,evidence,*dependency)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","measure","replay"))
    p.add_argument("path")
    p.add_argument("--pin")
    p.add_argument("--evidence")
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--parent-pin",required=True)
    p.add_argument("--parent-evidence",required=True)
    args = p.parse_args()
    dependency = args.parent.absolute(),args.parent_pin,args.parent_evidence
    if args.action=="replay":
        return replay(Path(args.path).absolute(),args.pin,args.evidence,*dependency)
    check(re.fullmatch("prefix-joint-[0-9]{2}",args.path) and args.evidence is None,"slot")
    slot = S.ROOT/".build"/args.path
    check(slot.resolve()==slot,"slot alias")
    if args.action=="build":
        check(args.pin is None,"unexpected pin")
        return build(slot,dependency)
    def stop(*_):
        raise RuntimeError("supervisor interrupted")
    for value in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(value,stop)
    check(P.pin(args.pin) and not (slot/"started").exists(),"pin or started slot")
    return measure(slot,args.pin,dependency)


if __name__=="__main__":
    print(dump(main()).decode(),end="")
