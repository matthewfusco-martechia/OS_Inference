"""Observe the original restore-service run with an optional MLX cache limit. Only run launches a job."""
from pathlib import Path
from hashlib import sha256
import runpy

HERE=Path(__file__).resolve().parent
DOCUMENTS=HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
SOURCE="12451d3914216cb8173150ce9e43ee4efe97575e9ec9f3fe16338abdf9bbf50d"
OBSERVER="e19bf5ac2f4a668cae4b051a3527134375be43782628038de25585034d02f9a9"
STAGE="d03fa1390829bd87c9656d8845c54a41f07b864aca4a2c3420de61d301468b5e"
PINS={
    8192:"414689ee63c11365660b74be71358d6d29bf7daf47063797e62652d853c06f11",
    32704:"466ecade03213c2245287abb25bf04f7203c7e1b7b27103ca5597b42c45750d8",
}
PROFILE="restore-service-phase-cap-v1"


def load(path,expected):
    if path.resolve(strict=True)!=path or sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("source")
    return runpy.run_path(str(path))


A=load(HERE.parent/"ProjectRestoreService/study.py",SOURCE)
V=load(HERE/"observer.py",OBSERVER)
S=load(HERE.parent/"ProjectRestoreCap/stage.py",STAGE)
F,C,JOBS,digest,encode,parse,check,same,bounded=(A[k] for k in
        ("F","C","JOBS","digest","encode","parse","check","same","bounded"))
FAIL=A["FAIL"]|{"phase","reference"}
bind=V["bind"]


def fingerprints(row):
    # Exclude all clocks, retain every forced token, admission and active branch.
    return digest(encode(dict(turns=[{k:t[k] for k in ("role","ids","status","slot","prompt_sha256","length","limit")}
                                      | {"usage":t.get("usage")} for t in row["turns"]],
                              snapshots=row["snapshots"],boundary=row["boundary"],
                              admissions=row["admissions"],disk=row["disk"])))


def anchors(parents,ctx):
    contracts={}
    short=None
    for n,h in PINS.items():
        root=DOCUMENTS/f"rs-{n}-01"
        ix=parse(bounded(root/"index.json",h))
        meta=ix["study"]
        data=root/"data"
        plan,files,report=A["inspect"](data,meta["pin"],parents,ctx,short)
        same(ix["files"],files,"reference")
        check(meta["kind"]=="restore-service" and meta["stopped"] is (n==32704)
              and report["complete"] is (n==8192) and report["evidence"]==meta["evidence"]
              and report["size"]==n and report["terminal"]["cleaned"] is True,"reference")
        same(parse(bounded(root/"verified.json",ix["report_sha256"])),report,"reference")
        count=report["terminal"]["verified"]
        check(count==(10 if n==8192 else 6) and report["forced_ids"]==(2112 if n==8192 else 576),
              "reference")
        if n==32704:
            check(report["terminal"]["reason"]=="peak" and
                  report["terminal"]["failed_guard"]["sampled_peak_bytes"]==12942002624,"reference")
        contracts[str(n)]=dict(pin=meta["pin"],stamp=meta["evidence"],index=h,binary=plan["build"]["binary"],
                               references=[fingerprints(parse(bounded(data/f"{i:02}.json",files[f"{i:02}.json"]))
                                                        ["row"]) for i in range(count)])
        short=(data,meta["pin"],meta["evidence"])
    return contracts


def prerequisite(fit8,fit32,ctx):
    parents=A["prerequisite"](fit8,fit32,ctx)
    return dict(parents,original=anchors(parents,ctx))


def plan(n,build,parents,ctx,short):
    base=bind(A["plan"],S=S,HERE=HERE,inspect=inspect)(n,build,parents,ctx,short)
    link=parents["original"][str(n)]
    check(link["index"]==PINS[n] and build["binary"]!=link["binary"],"reference")
    return dict(base,profile=PROFILE,original=link,observer=OBSERVER,generator=STAGE,
                inherited=["private_unlinked_append","phase_metadata_only"],
                cap_bytes=V["LIMIT"],cap_at_indices=[6,7,8,9],stock_stop_preserved=True)


registered=bind(A["registered"],plan=plan)


def verify_record(p,i,rec,start,ctx,refs,fresh,previous):
    data=dict(rec)
    data.pop("phases")
    result=A["verify_record"](p,i,data,start,ctx,refs,fresh,previous)
    sig=fingerprints(rec["row"])
    historical=p["original"]["references"]
    if i<len(historical):
        check(sig==historical[i],"reference")
    phase=V["complete"](p["size"],i,rec,A["api"]["estimate"])
    return dict(result,match_sha256=sig,historical_match=True if i<len(historical) else None,
                phase_summary=phase)


def inspect(folder,pin,parents,ctx,short):
    p,refs=registered(folder,pin,parents,ctx,short)
    files={"plan.json":pin}
    def take(name):
        raw=bounded(folder/name)
        files[name]=digest(raw)
        obj=parse(raw)
        check(raw==encode(obj),"noncanonical")
        return obj
    same(take("started"),dict(pin=pin),"supervision")
    term=take("terminal.json")
    count,reason=term["verified"],term["reason"]
    check(type(count) is int and 0<=count<=len(JOBS) and
          ((reason=="" and count==len(JOBS)) or reason in FAIL),"terminal")
    fail=None
    extra={}
    if reason:
        guard=term["failed_guard"]
        peak,loads=guard["sampled_peak_bytes"],guard["gpu_busy_pct"]
        check(type(peak) is int and 0<=peak<=1<<40 and type(loads) is list and len(loads)<=3
              and all(x is None or type(x) is int and 0<=x<=100 for x in loads) and
              {"sampled_peak_bytes","gpu_busy_pct"}<=set(guard)<=
              {"sampled_peak_bytes","gpu_busy_pct","phases"},"guard")
        if "phases" in guard:
            V["validate"](p["size"],min(count,len(JOBS)-1),guard["phases"],False,peak)
            fail=V["summarize"](guard["phases"])
        else:
            check(peak==0,"guard")
        if reason=="peak":
            check(peak>=F["LIMIT"] or any(max(x["peak"],x["rss_high"])>=F["LIMIT"]
                                           for x in guard.get("phases",{}).get("marks",[])),
                  "missing peak evidence")
        extra["failed_guard"]=guard
    previous=pin
    results,fresh,last=[],{},0
    for i in range(count+int(bool(reason) and count<len(JOBS))):
        name=f"{i:02}"
        start=F["marker"](pin,i,previous)
        same(take(name+".started"),start,"attempt order")
        if i==count:
            previous=files[name+".started"]
            break
        rec=take(name+".json")
        results.append(verify_record(p,i,rec,start,ctx,refs,fresh,last))
        previous,last=files[name+".json"],rec["ended_ns"]
    same(term,dict(pin=pin,verified=count,previous=previous,reason=reason,cleaned=reason!="cleanup",
                   **extra),"terminal")
    check(set(files)=={x.name for x in folder.iterdir()},"unexpected record")
    changed=all(x["phase_summary"]["limit_changed"] for x in results[6:])
    return p,files,dict(schema=1,profile=PROFILE,size=p["size"],pin=pin,evidence=digest(encode(files)),
        complete=not reason,terminal=term,failed_observation=fail,fit=p["fit"],short=p["short"],
        preserved_index=p["original"]["index"],caps_applied=not reason and count==10 and changed,
        cap_bytes=V["LIMIT"],original_failure_retained=True,jobs=results,
        verified_legacy=sum(r["historical_match"] is True for r in results),
        forced_ids=sum(r["forced_ids"] for r in results),
        fresh_agent_quality={r["action"]:r["scores"] for r in results[:4]},
        agent_quality_failures=[r["action"] for r in results[:4] if
                               not all(s["exact"] and s["stopped"] for s in r["scores"].values())],
        chat_quality_assessed=False,timing_eligible=False,release_qualified=False,live_admission=False)


def capture(*args):
    result=V["capture"](A,*args)
    # Distinguish an invalid reply from an actual threshold crossing.
    peak=result["row"].get("peak_mlx_bytes")
    check(type(peak) is int and peak>0,"phase")
    if peak>=F["LIMIT"] and not any(x["peak"]>=peak for x in result["phases"]["marks"]):
        raise ValueError("phase")
    return result


# Freeze the full supervisor, including swap and headroom fences, one-way attempt
# files, archive rechecks, private cleanup and rejection of partial reruns.
live=bind(A["live"],S=S)
preflight=bind(A["preflight"],live=live)
supervise=bind(A["supervise"],registered=registered,capture=capture,inspect=inspect,
               verify_record=verify_record,preflight=preflight,FAIL=FAIL)
seal=bind(A["seal"],inspect=inspect)
replay=bind(A["replay"],inspect=inspect,prerequisite=prerequisite)
main=bind(A["main"],plan=plan,live=live,inspect=inspect,prerequisite=prerequisite,seal=seal,
          supervise=supervise,__doc__=__doc__)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Restore cache experiment rejected. Check stages, controls and registration.") from None
