"""Rebuild the three-way comparison from records, including non-timing checks.
The chosen candidate and four fresh documents were fixed before validation.
Subsequent exploratory screens never enter the primary result.
"""
import json
import hashlib
from pathlib import Path
from statistics import mean, median
import sys

def require(v,why):
    if not v:
        raise ValueError(why)

def digest(xs):
    return hashlib.sha256(json.dumps(xs,separators=(",",":")).encode()).hexdigest()

def verify(rows,past,plan,candidate="dayf-attnlean-1536"):
    require(candidate in ("dayf-attnlean-1536","dayj-attnrectc-1536"),"Unregistered build")
    cases = [(8192,"history",candidate)]
    if candidate=="dayf-attnlean-1536":
        cases.append((32704,"grouped",candidate))
    return verify_cases(rows,past,plan,cases,5000161)

def verify_cases(rows,past,plan,cases,seed):
    """Check a complete paired experiment against an independently pinned plan."""
    result={}
    for n,prior,candidate in cases:
        require(n in (8192,32704) and str(n) not in result,"Unknown or repeated input length")
        methods=["original",prior,candidate]
        require(len(set(methods))==3,"Duplicate methods")
        raw=[r for r in rows if r["n"]==n and r["mode"] in methods]
        tests=[r for r in raw if r["phase"]=="holdout"]
        require(len(tests)==12,"Incomplete or duplicate comparison")
        audits=[r for r in raw if r["phase"]=="audit"]
        audits += [r for r in past if r["n"]==n and r["mode"]=="original" and r["phase"]=="audit"]
        require(len(audits)==3 and sorted(r["mode"] for r in audits)==sorted(methods),"Missing audit")
        require(len({r["cache_sha256"] for r in audits})==1 and all(
                r["active_bytes"]==n*40*8*144 for r in audits),"Different active cache")
        shaders=[r["metal_sha256"] for r in tests+audits if r["mode"]==candidate]
        require(len(shaders[0])==3 and all(d==shaders[0] for d in shaders),"Different Metal sources")
        for phase,group in [("audit",audits),("holdout",tests)]:
            for m in methods:
                subset=[r for r in group if r["mode"]==m]
                require(len({r["binary_sha256"] for r in subset})==1,"Changed binary")
                if m!=candidate or m in plan["sha_by_mode"]:
                    require(subset[0]["binary_sha256"]==plan["sha_by_mode"][m][int(phase=="audit")],"Changed baseline")
        results=[]
        for i,task in enumerate(("dictionary","logbook","program","routing","audit")):
            group=audits if task=="audit" else [r for r in tests if r["task"]==task]
            require(len(group)==3 and {r["mode"] for r in group}==set(methods),"Missing method")
            group=sorted(group,key=lambda x:methods.index(x["mode"]))
            a,b,c=group
            count=64 if task=="audit" else 256
            for r in group:
                require(r["ok"] and r["prediction_count"]==len(r["token_ids"])==count,"Wrong output count")
                require(r["tokens_sha256"]==digest(r["token_ids"]),"Changed predictions")
                require(r["reused_tokens"]==r["swapouts_pages"]==0,"Reuse or swap")
                require(r["seed"]==(827401+n if task=="audit" else seed+n+193*i),"Wrong prompt")
                require(r["split_projections"]==(0 if r["mode"]=="original" else (195 if n==8192 else 780)),"Wrong prefill")
                require(r["overlapped_attention"]==(0 if r["mode"]=="original" else (39 if n==8192 else 156)),"Wrong overlap")
                for k in ("prompt_sha256","task","seed","record_positions","mlx_revision","cache_allocated_bytes",
                          "expected","answer","exact_answer","correct_positions","token_ids"):
                    require(r[k]==a[k],"Divergence in "+k)
            if task!="audit":
                require(all(r["samples"]>=10 for r in group),"Missing memory samples")
                results.append(dict(task=task,exact=a["exact_answer"],positions=a["correct_positions"],
                    requested=len(a["expected"]),ids=count,ttft_s=[r["ttft_s"] for r in group],
                    peaks_gib=[r["peak_gib"] for r in group],tps=[r["decode_tps"] for r in group]))
        def summary(key,fn):
            return [fn(r[key][i] for r in results) for i in range(3)]
        times=summary("ttft_s",mean)
        peaks=summary("peaks_gib",max)
        result[str(n)]=dict(methods=methods,documents=len(results),predictions=sum(r["ids"] for r in results),
            cache_bytes=audits[0]["active_bytes"],digest=audits[0]["cache_sha256"],audit_predictions=64,
            exact=sum(r["exact"] for r in results),ttft_s=times,peak_gib=peaks,median_tps=summary("tps",median),
            wait_saved_pct=100*(1-times[2]/times[0]),past30=times[2]<times[0]*.70,
            seconds_to_30=times[2]-.7*times[0],seconds_vs_prior=times[1]-times[2],
            peak_saved_vs_prior_gib=peaks[1]-peaks[2],peak_saved_vs_prior_pct=100*(1-peaks[2]/peaks[1]),
            additional_vs_original_gib=peaks[2]-peaks[0],faster_than_prior=sum(r["ttft_s"][2]<r["ttft_s"][1] for r in results),
            lower_peak_than_prior=sum(r["peaks_gib"][2]<r["peaks_gib"][1] for r in results),
            lower_peak_than_original=sum(r["peaks_gib"][2]<r["peaks_gib"][0] for r in results),details=results)
    return result

if __name__=="__main__":
    folder=Path(sys.argv[1])
    night=folder.parent/"night1"
    read=lambda f:json.loads(f.read_text())
    if (folder/"controls.json").exists():
        controls=read(folder/"controls.json")
    else:
        controls=dict(trials=read(night/"trials.json"),plan=read(night/"plan.json"))
    records=read(folder/"trials.json")
    result=verify(records,controls["trials"],controls["plan"])
    extra="dayj-attnrectc-1536"
    if any(r["mode"]==extra and r["phase"]=="holdout" for r in records):
        result["followup_8192"]=verify(records,controls["trials"],controls["plan"],extra)["8192"]
    (folder/"verified.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for n,values in result.items():
        print(n,{k:v for k,v in values.items() if k not in ("details","digest")})
        print([(r["task"],r["positions"],r["requested"],r["exact"]) for r in values["details"]])
