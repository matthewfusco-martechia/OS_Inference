"""Replay actual default-budget replacement, refusal and recovery.

A separate diagnostic target observes the unmodified planner and audits each
live slot at both sides of a request. All controls use the same executable,
registered against all ten files. No timing comparisons.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import runpy

reg = runpy.run_path(str(Path(__file__).with_name("registration.py")))
ref, classic = reg["chat"], reg["classic"]
check, fields, compact, parse, work = (classic[k] for k in ("check","fields","compact","parse","work"))
ORDER = ["baseline","agent_a","agent_b","chat","edit_before","changed_width","edit_at",
         "agent_a","dropchat/edit_before","agent_a","reset/changed_width"]
SCHEDULE = [["ceiling",*ORDER]]
classic["PHASES"]["ceiling"] = SCHEDULE
reg["PHASES"]["ceiling"] = SCHEDULE
LIMIT = 2560 << 20
RESERVE = 2560*46080
COMMON = classic["BASE"]-{"reason"} | {"command","slot","before","after","allocation","state"}
DONE = {"reused","processed","allocated_bytes","cache_sha256","prefix_used"}


def trial_pin(binary, n):
    check(type(n) is int and n in (8192,32704),"wrong length")
    data = reg["registration"](binary)
    plan = dict(platform=classic["HOST"],binary_sha256=binary,driver_sha256=classic["DRIVER"],
                size=n,phase="ceiling",manifest_sha256=data["manifest_sha256"],
                model=reg["PROFILE"],schedule=SCHEDULE,cache_policy="warm files, new process for each command")
    return sha256((json.dumps(plan,indent=2,sort_keys=True)+"\n").encode()).hexdigest()


def geometry(index, n):
    # Count the old branch through commit. Public and private allocations round
    # separately. The shared mapping survives a width mismatch until reset.
    def pages(rows):
        return ((rows+511)//512)*512*46080
    held, prefix, previous = {}, 0, None
    for i,op in enumerate(ORDER):
        action, _, name = op.rpartition("/")
        d = index[n,name]
        check(d["project"]=="orchard","wrong owner")
        slot = {"owner":0,"agent_a":0,"agent_b":1,"chat":2}[d["session"]]
        if action=="dropchat":
            del held[2]
        if action=="reset":
            held,prefix,previous = {},0,None
        length = d["length"]
        words = length-1
        pieces = (words+2047)//2048
        width = (words+pieces-1)//pieces
        eligible = d["project_tokens"]//width*width
        create = eligible if i==0 else 0
        reused = 0
        if previous is not None and width==previous["width"]:
            available = work["common"](previous["ids"],d["ids"])
            reused = min(available,eligible,previous["project_tokens"])//width*width
        shared = reused or create
        old = prefix+sum(held.values())
        tail = pages(length+64-shared)
        chunk = 2048*46080 if create else 0
        extra = pages(create)+max(chunk,tail)
        required = old+extra+RESERVE
        allocation = dict(limit=LIMIT,reserve=RESERVE,shared_rows=shared,page=16384,held=old,tail=tail,
                          chunk=chunk,extra=extra,peak=old+extra,required=required,candidate=pages(create))
        if required<=LIMIT:
            held[slot] = tail
            if create:
                prefix,previous = pages(create),d
        yield dict(op=op,name=name,action=action,slot=slot,allocation=allocation,admitted=required<=LIMIT,
                   reused=reused,retained=prefix+sum(held.values()),shared=shared)


def compare(n,rows,index,controls):
    cells, trials, previous = {}, [], None
    for i,(r,g) in enumerate(zip(rows,geometry(index,n),strict=True)):
        slot, op, name = str(g["slot"]), g["op"], g["name"]
        c = index[n,name]
        if g["action"]=="dropchat":
            del cells["2"]
        if g["action"]=="reset":
            cells.clear()
        fields(r,"replacement",command=op,case=name,slot=g["slot"],sequence=i,route="ceiling",size=n,
               run=f"{n}-ceiling-00-{i}",length=c["length"],prompt_sha256=c["sha256"],audit=True,
               cancelled=False,before=cells,allocation=g["allocation"])
        check(set(r)==(COMMON|DONE if g["admitted"] else COMMON),"wrong evidence fields")
        if g["admitted"]:
            f = controls[name]
            fields(r,"admission or parity",state="complete",allocated_bytes=g["retained"],ids=f["ids"],
                   cache_sha256=f["cache_sha256"],prefix_used=g["shared"],reused=g["reused"],
                   processed=c["length"]-g["reused"])
            cells[slot] = f["cache_sha256"]
        else:
            fields(r,"deferred output",state="deferred",ids=[])
        fields(r,"retained histories",after=cells)
        end = classic["clocks"](r,previous)
        trials.append(dict(action=op,slot=g["slot"],state=r["state"],visible_s=r["visible_s"],
                           held_bytes=g["allocation"]["held"],required_bytes=g["allocation"]["required"],
                           retained_bytes=g["retained"],live_slots=len(cells),reused=r.get("reused")))
        previous = r
    return trials,end


def replay(root,n,pin,tokenizer):
    evidence, controls = {}, {}
    actual = root/f"{n}-ceiling"
    phases = [root/f"{n}-{p}" for p in ("controls","edits")]
    _, _, target, rows, (trace,) = classic["load_phase"](actual,evidence)
    check(pin==trial_pin(target,n)==evidence[actual.name+"/plan.json"],"wrong registration")
    src = classic["report"](phases,tokenizer)["lengths"][str(n)]
    check(not src["failures"] and not src["missing_fresh"] and src["comparisons"]==5,"bad reference")
    for path in phases:
        _, _, binary, requests, traces = classic["load_phase"](path,evidence)
        check(binary==target,"wrong fresh probe")
        check(all(t["power_start"]==t["power_end"]=="AC Power" for t in traces),"reference power")
        for r in requests:
            if r["route"]=="fresh":
                controls[r["case"]] = r
    tok = work["tokenizer"](tokenizer)
    index = classic["verify"]["fixture"](tok,work["FROZEN"])
    pairs, end = compare(n,rows,index,controls)
    process = classic["process"](trace,SCHEDULE[0],target,end)
    check(process["power"]=="AC Power" and process["samples"],"missing power or memory evidence")
    complete = sum(c["state"]=="complete" for c in pairs)
    return dict(size=n,release_qualified=False,limit_bytes=LIMIT,reserve_bytes=RESERVE,
                matched_ids=complete*64,matching_caches=complete,deferred=len(rows)-complete,
                checked_transitions=len(rows),trials=pairs,process=process,files=evidence,
                evidence_sha256=sha256(reg["encode"](evidence)).hexdigest(),
                scope="Decision and private KV integrity only. Explicit owner releases, no automatic eviction. "
                      "Every reference comes from the same probe. Audit times include cache checks. No concurrency or quality claim.")


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("pin","run","replay"))
    ap.add_argument("n",type=int,choices=(8192,32704))
    ap.add_argument("--binary",type=Path)
    ap.add_argument("--sidecar",type=Path)
    ap.add_argument("--stamp")
    ap.add_argument("--pin")
    ap.add_argument("--fixtures",type=Path)
    ap.add_argument("--root",type=Path)
    ap.add_argument("--tokenizer",type=Path)
    a = ap.parse_args()
    os.umask(0o077)
    if a.mode=="replay":
        print(json.dumps(replay(a.root,a.n,a.pin,a.tokenizer),indent=2,sort_keys=True))
    else:
        identity = reg["replay"](a.sidecar,a.stamp)
        pin = trial_pin(identity["binary_sha256"],a.n)
        if a.mode=="run":
            check(pin==a.pin,"wrong pin")
            target = a.root/f"{a.n}-ceiling"
            drv = ref["load_driver"]()
            drv.PROBE = a.binary.resolve()
            check(drv.power()=="AC Power" and drv.platform()==classic["HOST"] and
                  drv.file_hash(drv.PROBE)==identity["binary_sha256"],"wrong host or executable")
            drv.SEQUENCES["ceiling"] = SCHEDULE
            drv.campaign(a.fixtures.resolve(),target,a.n,"ceiling")
            reg["replay"](a.sidecar,a.stamp,[target],model=Path(os.environ["OSCILLA_MODEL_DIR"]),binary=drv.PROBE)
            check(sha256((target/"plan.json").read_bytes()).hexdigest()==pin,"unexpected measured plan")
        print(pin)
