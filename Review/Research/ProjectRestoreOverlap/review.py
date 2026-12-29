"""Read-only allocation and timing-window checks on previously authenticated restore panels."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
STAGE = runpy.run_path(str(HERE/"stage.py"))
COLLECTOR = "416394dd87d8f354a4ef5400070afdf88da7bd3aec0bb6ffd43a52638a1686d7"
REGISTERED = {
    "rs-8192-01":"414689ee63c11365660b74be71358d6d29bf7daf47063797e62652d853c06f11",
    "rs-32704-01":"466ecade03213c2245287abb25bf04f7203c7e1b7b27103ca5597b42c45750d8",
    "rc-8192-01":"e578c8de1d0b82539eb1c68439ef13c31c8a7d8baaa1551ea3f81a3a101bd33c",
}
require,digest,encode = (STAGE[k] for k in ("require","digest","encode"))
study = HERE.parent/"ProjectRestoreCapCheck/study.py"
require(study.resolve()==study and sha256(study.read_bytes()).hexdigest()==COLLECTOR,"collector")
CAP = runpy.run_path(str(study))
OBS = CAP["V"]
estimate = CAP["A"]["api"]["estimate"]
ROW, FOREGROUND, KV_LIMIT, HARD = 46080, 2560*46080, 2560<<20, 12<<30


def geometry(n, i):
    """Sizes of logical tensors only, without assumptions about allocation/donation."""
    s = STAGE["expected"](n,i,"history")
    prior,live,pitch = (s[k] for k in ("prefix_rows","chunk_rows","prefix_capacity"))
    length = prior + live
    tail = (n - prior + 64 + 511)//512*512*ROW
    held = pitch*ROW + tail + FOREGROUND
    required = held + tail + FOREGROUND
    active = required <= KV_LIMIT
    require(active == bool(s["sites"]), "unexpected admission")
    # eval(tail.layers) needs only layers 0..38 attention to obtain layer 39's cache.
    pair = length * (8*2*(64+4+4)) if active else 0
    return dict(shared_rows=prior, capacity_rows=pitch, new_rows=live, served=active,
                kv_required_bytes=required, retained_kv_bytes=held+tail*active,
                private_tail_bytes=tail, mapped_capacity_bytes=pitch*ROW,
                concatenation_one_operand_bytes=pair//2,
                concatenation_pair_bytes=pair, nominal_39_layer_volume_bytes=39*pair,
                unchanged_dense_pair_bytes=4096*length if active else 0,
                extra_bounds_payload_bytes=8 if active else 0)


def data_file(path, pin=None):
    require(path.resolve()==path and path.is_file() and 0<path.stat().st_size<16<<20,"receipt")
    raw=path.read_bytes()
    require(pin is None or digest(raw)==pin, "changed receipt")
    return raw


def sealed(folder, pin, evidence, files=None):
    """Caller supplies already replayed plan and evidence pins. Reject any incomplete inventory."""
    root=Path(folder).absolute()
    require(root.resolve()==root and root.is_dir(),"missing archive")
    raw=data_file(root/"terminal.json")
    term=json.loads(raw)
    count=term["verified"]
    require(type(count) is int and 0<=count<=10 and term["pin"]==pin and term["cleaned"] is True,
            "terminal")
    names={"plan.json","started","terminal.json"}
    names.update(f"{i:02}.{ext}" for i in range(count) for ext in ("json","started"))
    if term["reason"]:
        require(count<10 and term["reason"]=="peak","unsupported stopped panel")
        names.add(f"{count:02}.started")
    else:
        require(count==10,"incomplete panel")
    require({f.name for f in root.iterdir()}==names,"extra or missing item")
    contents={k:data_file(root/k) for k in names}
    hashes={k:digest(v) for k,v in contents.items()}
    require(contents["terminal.json"]==raw and hashes["plan.json"]==pin and
            digest(encode(hashes))==evidence and (files is None or hashes==files),"seal")
    plan=json.loads(contents["plan.json"])
    require(plan["ceiling_bytes"]==KV_LIMIT and plan["reserve_bytes"]==FOREGROUND and
            plan["sample_limit"]==HARD and plan["jobs"]==list(CAP["JOBS"]),"scope")
    records=[json.loads(contents[f"{i:02}.json"]) for i in range(count)]
    return plan,term,records


def published(name):
    folder=ARCHIVE/name
    index=json.loads(data_file(folder/"index.json",REGISTERED[name]))
    meta=index["study"]
    report=json.loads(data_file(folder/"verified.json",index["report_sha256"]))
    plan,term,records=sealed(folder/"data",meta["pin"],meta["evidence"],index["files"])
    require(meta["pin"]==report["pin"] and meta["evidence"]==report["evidence"]
            and report["terminal"]==term and len(records)==len(report["jobs"])
            and report["complete"] is not meta["stopped"] and not report["release_qualified"]
            and not report["chat_quality_assessed"],"report")
    for record,job in zip(records,report["jobs"]):
        series=record["trace"]["samples"]
        require(max(map(estimate,series))==job["sampled_peak_bytes"]==record["trace"]["sampled_peak_bytes"]
                and record["row"]["peak_mlx_bytes"]==job["peak_mlx_bytes"],"reported peak")
    return plan,term,records,report


def window(rec, role="b"):
    """Separate B's generate call from earlier work and use only synchronously ordered callbacks."""
    row=rec["row"]
    turns=[t for t in row["turns"] if t["role"]==role]
    require(len(turns)==1,"turn count")
    b=turns[0]
    samples=[(round(x["seconds"]*1e9)-row["entry_offset_ns"],estimate(x)) for x in rec["trace"]["samples"]]
    peak=max(size for _,size in samples)
    require(peak==rec["trace"]["sampled_peak_bytes"] and all(b[0]>a[0] for a,b in zip(samples,samples[1:])),
            "process samples")
    eligible=b["status"]=="served"
    before=[(t,k) for t,k in samples if eligible and b["start_ns"]<t<b["first_ns"]]
    highest=[t for t,k in samples if k==peak]
    return dict(process_bytes=peak, before_first_samples=len(before),
                before_first_max_bytes=max((k for _,k in before),default=None),
                all_maxima_before_first=eligible and all(b["start_ns"]<t<b["first_ns"] for t in highest),
                first_peak_after_b_start_ns=highest[0]-b["start_ns"],
                first_peak_to_b_callback_ns=b["first_ns"]-highest[0] if eligible else None)


def trial_window(rec, reference, n, i, arm):
    """After independent verification of both records, check extra fields and window coverage."""
    row = STAGE["strip_history"](rec["row"],n,i,arm)
    marks = rec["row"]["history"]["marks"]
    require(reference["row"]["size"]==n and reference["row"]["action"]==row["action"]
            and CAP["fingerprints"](row)==CAP["fingerprints"](reference["row"]),"control drift")
    OBS["complete"](n,i,dict(rec,row=row),estimate)
    if not marks:
        return dict(served=False, samples=0, window_bytes=None, timing=False)
    phases = {x["point"]:x for x in rec["phases"]["marks"]}
    require(phases[8]["peak"]<=marks[0][3]<=marks[1][3]<=phases[9]["peak"],"peak scope")
    start,end = [x[0]+row["entry_offset_ns"] for x in marks]
    series = rec["trace"]["samples"]
    inner = [estimate(x) for x in series if start<round(x["seconds"]*1e9)<end]
    return dict(served=True, samples=len(inner), window_bytes=max(inner,default=None),
                window_ns=end-start, initial_active=marks[0][1], post_eval_active=marks[1][1],
                post_eval_cache=marks[1][2], previous_high=marks[0][3], post_eval_high=marks[1][3],
                process=window(rec), timing=arm!="audit")


def inspect(n,i,rec,fresh_delta):
    require(rec["row"]["size"]==n and rec["row"]["action"]==CAP["JOBS"][i],"case")
    scope=OBS["complete"](n,i,rec,estimate)
    marks=rec["phases"]["marks"]
    at={m["point"]:m for m in marks}
    g=geometry(n,i)
    b=rec["row"]["admissions"][3]
    require(b["required_bytes"]==g["kv_required_bytes"] and b["accepted"] is g["served"]
            and b["held_prefix_bytes"]==g["mapped_capacity_bytes"]
            and b["held_private_bytes"]==g["private_tail_bytes"]+FOREGROUND
            and b["tail_bytes"]==g["private_tail_bytes"] and b["chat_reserve_bytes"]==FOREGROUND
            and b["shared_rows"]==g["shared_rows"] and b["ceiling_bytes"]==KV_LIMIT,"ledger")
    served=[t for t in rec["row"]["turns"] if t["status"]=="served"]
    require(served[-1]["usage"]["allocated_bytes"]==g["retained_kv_bytes"],"retained KV")
    delta=at[6]["peak"]-at[5]["active"]
    # Report differences. Never infer that MLX active and resident process bytes coincide.
    expectations={5:g["mapped_capacity_bytes"]+g["private_tail_bytes"]+4*n,
                  6:g["mapped_capacity_bytes"]+g["private_tail_bytes"]+4*n+FOREGROUND,
                  7:g["private_tail_bytes"]+FOREGROUND,8:g["private_tail_bytes"]+FOREGROUND,
                  9:g["retained_kv_bytes"]-g["mapped_capacity_bytes"]}
    residual={OBS["NAMES"][p]:at[p]["active"]-at[4]["active"]-v for p,v in expectations.items()}
    return dict(index=i, geometry=g, process=window(rec), kv_model_residual_bytes=residual,
                max_cache_at_marks_bytes=scope["max_observed_cache_bytes"],
                mlx_peak_bytes=at[12]["peak"],
                mlx_peak_first_seen=OBS["NAMES"][next(m["point"] for m in marks if m["peak"]==at[12]["peak"])],
                peak_at_chat_end_minus_start_active_bytes=delta,
                difference_from_standalone_chat_bytes=delta-fresh_delta)


def summarize(series,n,original,short=None):
    p,term,records=series
    source,_,old,report=original
    identities=[CAP["fingerprints"](r["row"]) for r in old]
    require(p["size"]==source["size"]==n and p["profile"]==CAP["PROFILE"]
            and p["collector"]==COLLECTOR and p["cap_bytes"]==192<<20
            and p["build"]["release"]==source["build"]["release"]
            and p["original"]["references"]==identities and p["original"]["stamp"]==report["evidence"]
            and p["original"]["pin"]==report["pin"] and p["short"]==short
            and term["verified"]>=6, "control mismatch")
    STAGE["C"]["validate_build"](p["build"])
    fresh={}
    panels=[]
    for i,r in enumerate(records):
        phase=OBS["complete"](n,i,r,estimate)
        if i<len(old):
            require(CAP["fingerprints"](r["row"])==identities[i],"G64 control")
        if i<5:
            t,=r["row"]["turns"]
            fresh[(t["role"],i in (2,3))]=t
        if i==4:
            marks={m["point"]:m for m in r["phases"]["marks"]}
            fresh_delta=marks[6]["peak"]-marks[5]["active"]
        if i>=6:
            require(phase["limit_changed"],"no cap change")
            for t in r["row"]["turns"]:
                if t["status"]!="served":
                    require(n==32704 and (i,t["role"]) in ((8,"b"),(9,"replace-a")) and not t["ids"],"refusal")
                    continue
                ref=fresh[(t["role"],i>=8 and t["role"]!="chat")]
                require(t["ids"]==ref["ids"] and t["prompt_sha256"]==ref["prompt_sha256"]
                        and t["usage"]["cache_sha256"]==ref["usage"]["cache_sha256"],"active parity")
            panels.append(inspect(n,i,r,fresh_delta))
    failure=None
    if term["reason"]:
        guard=term["failed_guard"]
        obs=guard.get("phases")
        if obs is not None:
            OBS["validate"](n,term["verified"],obs,False,guard["sampled_peak_bytes"])
        failure=dict(index=term["verified"],reason=term["reason"],
                     sampled_peak_bytes=guard["sampled_peak_bytes"],
                     observed=OBS["summarize"](obs) if obs else None)
    return dict(size=n,completed=len(records),stopped=failure,standalone_chat_delta_bytes=fresh_delta,
                original_agent_failures=report["agent_quality_failures"],cases=panels)


def review(long=None):
    old8=published("rs-8192-01")
    old32=published("rs-32704-01")
    short=published("rc-8192-01")
    term=old32[1]
    require(term["verified"]==6 and term["reason"]=="peak" and old32[3]["forced_ids"]==576 and
            term["failed_guard"]["sampled_peak_bytes"]==12942002624 and
            "phases" not in term["failed_guard"],"changed original 32K stop")
    result=dict(original_32k=dict(job=6,excess_bytes=12942002624-HARD,phase=None,
                                  agent_failures=old32[3]["agent_quality_failures"]),
                original_8k=[window(r) for r in old8[2][6:]],cap_8k=summarize(short[:3],8192,old8),
                long_status="no sealed input supplied",peak_savings_bytes=None,
                allocation_credit=False,release_qualified=False,chat_quality_assessed=False)
    if long is not None:
        folder,pin,evidence=long
        require(Path(folder).name in ("rc-32704-01.sealed","data") and pin and evidence,"sealed long panel")
        link={k:short[3][k] for k in ("pin","evidence")}
        series=sealed(folder,pin,evidence)
        require(series[0]["build"]==short[0]["build"],"different cap binary")
        result["cap_32k"]=summarize(series,32704,old32,link)
        result["long_status"]="stopped" if result["cap_32k"]["stopped"] else "complete"
    return result


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--long",nargs=3,metavar=("SEALED_DIR","PLAN_PIN","EVIDENCE_PIN"))
    print(json.dumps(review(cli.parse_args().long),sort_keys=True,indent=2,allow_nan=False))
