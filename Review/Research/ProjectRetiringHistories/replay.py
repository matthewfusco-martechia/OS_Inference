"""Supplementary CPU replay of the two published inventories. No native or model calls."""
from pathlib import Path
from hashlib import sha256
import json
import runpy

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
PINS={
    "inventory-32704-01":"e3e9ed62ef14e50fef751b3ca8919760d61b92747b0122ea813f4ff4fa4d6ac9",
    "rc-8192-01":"e578c8de1d0b82539eb1c68439ef13c31c8a7d8baaa1551ea3f81a3a101bd33c",
}
G64,K32=46080,48640
CAP=2560<<20
MAX=(1<<64)-1


def check(value,reason="invalid retirement evidence"):
    if not value:
        raise ValueError(reason)


def encode(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def pinned(path,expected):
    check(path.resolve()==path and path.is_file() and path.stat().st_size<16<<20,"file")
    data=path.read_bytes()
    check(digest(data)==expected,"pin")
    return data


def module(rel,pin):
    path=HERE.parent/rel
    pinned(path,pin)
    return runpy.run_path(str(path))


INV=module("ProjectWidthInventory/inventory.py","15e32955faa8b221a9360186401055dda179e253296f2ffbc0d6535568cffd3e")
OBS=module("ProjectRestoreCapCheck/observer.py","e19bf5ac2f4a668cae4b051a3527134375be43782628038de25585034d02f9a9")


def archive(name):
    root=ARCHIVE/name
    ix=json.loads(pinned(root/"index.json",PINS[name]))
    report=json.loads(pinned(root/"verified.json",ix["report_sha256"]))
    meta,files=ix["study"],ix["files"]
    check(not meta["stopped"] and report["complete"] is True and report["release_qualified"] is False)
    check(files["plan.json"]==report["pin"]==meta["pin"] and
          digest(encode(files))==meta["evidence"]==report.get("stamp",report.get("evidence")))
    path=root/"data"
    check(set(files)=={f.name for f in path.iterdir()},"inventory")
    data={k:pinned(path/k,v) for k,v in files.items()}
    return report,[json.loads(data[k]) for k in sorted(files) if k.endswith(".json") and k[0].isdigit()]


def rounded(n):
    return (n+511)//512*512


def decision(row,q,debt=0):
    """Restricted CPU arithmetic for the measured 32K inputs. Return a lower bound only."""
    check(row in (G64,K32) and type(debt) is int and 0<=debt<=MAX)
    check(set(q)==set("work prompt output shared candidate page prefix private flight limit reserve".split())
          and all(type(x) is int and 0<=x<=MAX for x in q.values()))
    check(q["page"]==16384 and q["reserve"]==2560*row and 0<q["limit"]<=CAP)
    for k in ("prefix","private","flight"):
        check(q[k]%row==0 and (q[k]//row)%512==0)
    work,n,limit,past,candidate=q["work"],q["prompt"],q["output"],q["shared"],q["candidate"]
    if work==3:
        check(0<n<=2048 and 0<limit<=256 and not (past or candidate))
    else:
        check(work in (0,1) and n==32704 and limit==64 and past in (0,30660) and not q["flight"])
        if work==0:
            check(candidate==0 and rounded(past)*row<=q["prefix"])
        else:
            check(candidate==past==30660 and not q["prefix"])
    held=q["prefix"]+q["private"]+q["flight"]+debt
    mapping=rounded(candidate)*row
    temp=2048*row if work==1 else 0
    tail=rounded(n+limit-past)*row
    extra=mapping+max(temp,tail)
    peak=held+extra
    required=peak+(0 if work==3 else q["reserve"])
    check(required<=MAX,"overflow")
    return dict(held=held,chunk=temp,candidate=mapping,tail=tail,extra=extra,peak=peak,required=required,
                accepted=required<=q["limit"])


def veto(row,q,debt,parent=None):
    """Unobserved retirement can veto. Even a full-size fit is not permission."""
    check((parent is not None)==bool(q["flight"]),"missing parent")
    current=decision(row,q,debt)["required"]
    protected=0
    if parent is not None:
        check(parent["work"] in (0,1) and q["work"]==3 and
              all(q[k]==parent[k] for k in ("limit","reserve","prefix","private","page")))
        p=decision(row,parent,debt)
        check(p["extra"]==q["flight"],"flight")
        protected=p["required"]
    total=max(current,protected)
    return dict(request_bytes=current,parent_bytes=protected,
                status="insufficient" if total>q["limit"] else "pending" if debt else "no_extra_veto")


def projection(source,retired,row):
    """G64 is counterfactual. Rescale capacities and the protected reserve, never active lengths."""
    check(row in (G64,K32) and retired["pitch"] in (2560,32768)
          and retired["bytes"]==retired["pitch"]*K32 and retired["planes"]==240)
    for k in ("private","prefix","flight","reserve"):
        check(source[k]%K32==0)
    q=dict(source,**{k:source[k]//K32*row for k in ("private","prefix","flight","reserve")})
    request=decision(row,q)
    old=retired["pitch"]*row
    nested=dict(q,work=3,prompt=160,shared=0,candidate=0,flight=request["extra"])
    out=dict(retry_nominal_bytes=request["required"],prior_backing_bytes=old,
             if_prior_still_held=veto(row,q,old),
             if_paused_with_ticket=veto(row,nested,old,q))
    if retired["pitch"]==32768:
        # Minimum whole-layer count still outstanding that crosses this cap.
        per=old//40
        layers=(CAP-request["required"])//per+1
        check(1<=layers<=40)
        out["sensitivity_only"]=dict(layers=layers,layer_bytes=per,
            at_crossing=veto(row,nested,layers*per,q),one_less=veto(row,nested,(layers-1)*per,q))
    return out


def transition(i,events):
    """No absolute callbacks, ID labels, private data or output tokens in the result."""
    check(i in (3,4))
    e=events[0]
    samples=e["inventory"]["samples"]
    admissions=[x for x in samples if x["phase"]=="admit"]
    check([x["attempt"] for x in admissions]==[1,2,3,4])
    a,t,prev,launch=admissions
    check(t["input"]["flight"]==a["decision"]["extra"])
    check(veto(K32,t["input"],0,a["input"])["status"]=="no_extra_veto")
    check(launch["decision"]["accepted"] and launch["input"]["flight"]==0)
    tx=e["contract" if i==3 else "deferral"]
    check(tx["before"]==tx["after"])
    if i==3:
        check(prev["decision"]["accepted"] and len(tx["ids"])==4 and
              prev["held"]==launch["held"] and prev["input"]==launch["input"])
        ready,=[x for x in samples if x["attempt"]==3 and x["phase"]=="ready"]
        old,=ready["next"]
        check(old["slot"]==1 and old["shared"]==30660 and
              not any(x["attempt"]==3 and x["phase"]=="commit" for x in samples))
        stamp=tx["end_ns"]
    else:
        check(not prev["decision"]["accepted"] and tx["callbacks"]==0
              and tx["end_ns"]<tx["release_ns"]<tx["released_ns"])
        old,ticket=prev["held"]
        check(old["slot"]==0 and old["shared"]==0 and ticket["slot"]==2 and launch["held"]==[ticket]
              and tx["retained"]=={"2":tx["before"]["2"]})
        stamp=tx["released_ns"]
    check(stamp<launch["at_ns"] and all(x["allocation"]!=old["allocation"] for x in launch["held"]))
    outcomes={label:projection(launch["input"],old,row) for label,row in (("k32",K32),("g64_model",G64))}
    if i==4:
        check(outcomes["k32"]["if_prior_still_held"]["request_bytes"]==prev["decision"]["required"])
    return dict(index=i,exit="cancelled_B" if i==3 else "detached_A",
                measured=dict(exit_to_admit_ns=launch["at_ns"]-stamp,
                              first_attempt_bytes=prev["decision"]["required"],
                              retry_bytes=launch["decision"]["required"],observed_active_rows=old["active"],
                              observed_pitch=old["pitch"],observed_bytes=old["bytes"]),
                physical_retirement_confirmed=False,model=outcomes)


def review():
    cap,short=archive("rc-8192-01")
    inv,records=archive("inventory-32704-01")
    check(len(short)==10 and len(records)==5 and cap["forced_ids"]==2112 and
          inv["whole_device_bound_bytes"] is None and inv["dispatch_authorized"] is False)
    cache=[]
    for i,r in enumerate(short):
        sample=r["trace"]["sampled_peak_bytes"]
        OBS["validate"](8192,i,r["phases"],True,sample)
        check(sample==cap["jobs"][i]["sampled_peak_bytes"] and r["row"]["size"]==8192)
        if i>=6:
            check(all(a["chat_reserve_bytes"]==2560*G64 for a in r["row"]["admissions"]))
            cache+= [m["cache"] for m in r["phases"]["marks"]]
    count=0
    for i,r in enumerate(records):
        events=r["events"]
        receipt=events[0]["inventory"]
        check(encode(INV["verify"](i,events,receipt))==encode(inv["runs"][i]["inventory"]))
        for sample in receipt["samples"]:
            if sample["phase"]=="admit":
                check(encode(decision(K32,sample["input"]))==encode(sample["decision"]),"native decision drift")
                count+=1
    check(count==inv["admissions"]==11 and cap["cap_bytes"]==192<<20)
    return dict(checked_native_admissions=count,
                observed_g64_8k=dict(cache_setting_bytes=cap["cap_bytes"],largest_cache_mark_bytes=max(cache),
                  max_loaded_sample_bytes=max(x["sampled_peak_bytes"] for x in cap["jobs"][6:])),
                transitions=[transition(i,records[i]["events"]) for i in (3,4)],
                physical_overlap_measured=False,detached_credit_bytes=0,whole_device_bound_bytes=None,
                dispatch_authorized=False)


if __name__=="__main__":
    print(json.dumps(review(),sort_keys=True,indent=2))
