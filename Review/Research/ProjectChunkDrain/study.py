"""One-shot 32K tight-cache graph waits. All waits and samples stay inside the parent clocks."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = "1c45f8ce9b219be7791358d93d0f460dbf03188b9faf77510c561b79d5bb77f8"
STAGE = "c18c27f198dac5ce8bfc8d13fdc822b958dbeeee14f0d461fb34cafc4ee39590"
FROZEN = HERE.parents[1]/"docs/prefill/project-cycle2/evidence/tight-01/data"
PLAN = "29b6a78fd8eb49c2b72d2f24cc20370d65e10bd26915853d71e291ef5b50b972"
STAMP = "2d44c20521536da1bd302dfb6cd737f20180421614490cc468bf4060c29478e6"
path = HERE.parent/"ProjectTightCache/study.py"
if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != PARENT:
    raise ValueError("Unexpected parent")
P = runpy.run_path(str(path))
T, G, bind, check, same, put, digest, enc = (P[k] for k in ("T","G","bind","check","same","put","digest","enc"))
S = P["load"](HERE/"stage.py", STAGE)
JOBS = [name for name in P["JOBS"] if "-32704-" in name]*2
ARMS = [0,1,1,0,2,0,0,2]
POINTS = ("chunk layers wait start_ns stop_ns observed_ns mlx_active mlx_cache mlx_peak "
          "footprint footprint_peak rss rss_peak").split()
EXTRA = {"chunk_cadence", "chunk_points"}
FIELDS = P["FIELDS"] | EXTRA
HIGH = ["lifetime_rss","reported_footprint_peak","task_footprint_peak","task_resident_peak"]
MIN_SAVED = 64<<20
MAX_PERCENT = 3


def history():
    old, _, d = P["review"](FROZEN, PLAN)
    check(d["complete"] and d["verified"]==8 and d["evidence"]==STAMP, "tight-01")
    anchors = {}
    for j, r in zip(old["jobs"],d["rows"]):
        if r["tight_decision"]==1 and j["n"]==32704:
            anchors[r["job"]] = (j,r)
    check(set(anchors)==set(JOBS) and len(anchors)==2, "archived inputs")
    return anchors


def registration(build):
    anchors = history()
    plan = bind(T["registration"],S=S,STAGE=STAGE,JOBS=JOBS,HERE=HERE)(build)
    for j,arm in zip(plan["jobs"],ARMS):
        old, row = anchors[j["archive"]]
        check(j["arm"]=="current" and j["route"]=="m5attnl" and j["n"]==32704 and
              j["settings"]=={"OS_M5_UNIFIED":"resident-fused","OS_M5_UNIFIED_STRICT":"1"} and
              j["pitch"]==old["stock_pitch"]==33792 and j["allocated"]==33792*G["ROW"], "route")
        j.update(tight=1, pitch=32768, allocated=32768*G["ROW"], stock_pitch=j["pitch"])
        same(j, dict(old,index=j["index"],binary=j["binary"]), "parent job")
        j.update(cadence=arm, prior_active=row["active_sha256"], prior_prompt=row["prompt_after_sha256"])
    plan["code"].update(tight_study=PARENT,tight_stage=S["PREVIOUS"],timed_study=P["PARENT"],
                        geometry=P["GEOMETRY"],monitor_template=S["TEMPLATE"])
    return dict(plan,study="tight-32k-late-chunk-drain-v1",parent_plan=PLAN,parent_evidence=STAMP,
                reservation_flag="OS_TIGHT_CACHE=1",cadence_flag="OS_CHUNK_DRAIN",arms=ARMS,
                sites=POINTS,waits=[0,9,161],protected_chat_bytes=G["CHAT"],planner_limit=G["CEILING"],
                min_saved_bytes=MIN_SAVED,max_ttft_tax_percent=MAX_PERCENT,no_increase=HIGH,
                adaptive_authority=False,allocation_bound_bytes=None)


def marker(pin,previous,i):
    return dict(pin=pin,previous=previous,index=i,archive=JOBS[i],tight=1,cadence=ARMS[i])


def schedule(arm):
    check(type(arm) is int and arm in (0,1,2), "unknown cadence")
    points = []
    for c in range(1,17):
        points.append([c,0,0])
        if c>8:
            points.extend([c,i,int(arm==2)] for i in range(2,40,2))
        points.append([c,40,int(arm>0 and c>=8)])
    return points + [[16,41,0],[16,42,0]]


def monitor(a,j):
    arm, pts = a["chunk_cadence"], a["chunk_points"]
    sites = schedule(arm)
    check(arm == j["cadence"] and type(pts) is list and len(pts)==len(sites)==186,"cadence")
    previous = 0
    highs = [0,0,0]
    for expected, r in zip(sites,pts):
        check(type(r) is list and len(r)==len(POINTS) and
              all(type(x) is int and 0<=x<1<<63 for x in r) and r[:3]==expected,"point")
        check(previous<=r[3]<=r[4]<=r[5]<a["first_ns"] and (not r[2] or r[4]>r[3]),"point clock")
        previous = r[5]
        check(r[8]>=r[6] and 0<r[9]<=r[10] and 0<r[11]<=r[12] and
              all(v>=prior for v,prior in zip(r[8::2],highs)), "watermarks")
        highs = r[8::2]
    check(highs[0]>0 and sum(r[2] for r in pts)==(0,9,161)[arm], "missing observation")
    # Maxima are separate observations. Peaks can move between counters.
    def first(k):
        return next(p[:2] for p in pts if p[k] == pts[-1][k])
    by_chunk = []
    for n in range(1,17):
        rows = [p for p in pts if p[0]==n]
        by_chunk.append(dict(chunk=n,begin_ns=rows[0][3],end_ns=rows[-1][5],
            wait_ns=sum(p[4]-p[3] for p in rows if p[2]),
            mlx_active_high_sample=max(p[6] for p in rows),mlx_cached_high_sample=max(p[7] for p in rows),
            mlx_peak=rows[-1][8],task_footprint_peak=rows[-1][10],task_resident_peak=rows[-1][12]))
    return dict(cadence=arm,waits=sum(r[2] for r in pts),wait_ns=sum(c["wait_ns"] for c in by_chunk),
                chunk_wait_ns=sum(r[4]-r[3] for r in pts if r[2] and r[1]==40),
                monitor_read_ns=sum(r[5]-r[4] for r in pts),
                first_seen=dict(mlx_peak=first(8),footprint_peak=first(10),rss_peak=first(12)),
                mlx_peak=highs[0],task_footprint_peak=highs[1],task_resident_peak=highs[2],chunks=by_chunk)


def side(raw,j):
    prefix = (" ".join(j["marker"])+"\n").encode() + T["SIG"]
    check(raw.startswith(prefix) and raw.endswith(b"\n"), "route")
    obj = T["parse"](raw[len(prefix):-1])
    check(type(obj) is dict and set(obj)==FIELDS and
          prefix+json.dumps(obj,separators=(",",":"),allow_nan=False).encode()+b"\n"==raw,"state encoding")
    P["side"](prefix+enc({k:v for k,v in obj.items() if k not in EXTRA}),j)
    monitor(obj,j)
    return obj


previous = bind(T["validate"],side=side,FIELDS=FIELDS)
checked = bind(P["validate"],previous_validate=previous)


def validate(event,j,previous,end):
    row,end = checked(event,j,previous,end)
    row.update(monitor(event["state"],j))
    check(row["task_footprint_peak"]<=row["reported_footprint_peak"], "footprint time order")
    if max(row[k] for k in HIGH)>=T["LIMIT"]:
        row["issues"].append("task_peak")
    for field,anchor in (("active_sha256","prior_active"),("prompt_after_sha256","prior_prompt")):
        if row[field]!=j[anchor]:
            row["issues"].append("prior_"+field)
    return row,end


def compare(control,variant):
    check(control["cadence"]==0 and variant["cadence"] in (1,2) and
          control["job"]==variant["job"] and not (control["issues"] or variant["issues"]) and
          control["matched_ids"]==variant["matched_ids"]==64 and
          all(control[k]==variant[k] for k in ("active_sha256","prompt_after_sha256","active_bytes",
                                               "allocated_bytes","pitch","correct_positions","exact_answer")),
          "unmatched pair")
    delta = {k:variant[k]-control[k] for k in HIGH+["sampled_peak_bytes","first_ns","visible_ns",
                           "last_ns","through_audit_ns","mlx_peak","monitor_read_ns"]}
    holds = []
    if delta["sampled_peak_bytes"] > -MIN_SAVED:
        holds.append("sampled_savings")
    holds += [k for k in HIGH if delta[k]>0]
    if delta["first_ns"]*100 > control["first_ns"]*MAX_PERCENT:
        holds.append("ttft_tax")
    return dict(archive=control["job"],cadence=variant["cadence"],control_index=control["index"],
                variant_index=variant["index"],variant_minus_control=delta,
                ttft_tax_percent=100*delta["first_ns"]/control["first_ns"],
                wait_ns=variant["wait_ns"],holds=holds)


def review(root,pin,pending=False):
    plan,files,doc = bind(T["review"],registration=registration,validate=validate,marker=marker)(root,pin,pending)
    pairs = []
    for i in range(0,len(doc["rows"])-1,2):
        rows = doc["rows"][i:i+2]
        if not any(r["issues"] for r in rows):
            pairs.append(compare(*sorted(rows,key=lambda r:r["cadence"])))
    passed = []
    if doc["complete"] and len(pairs)==4:
        for arm in [1,2]:
            group = [p for p in pairs if p["cadence"]==arm]
            if {x["archive"] for x in group}==set(JOBS) and not any(x["holds"] for x in group):
                passed.append(arm)
    return plan,files,dict(doc,pairs=pairs,first_passing_cadence=next(iter(passed),None),
                           allocation_bound_bytes=None,persistent_use=False)


def capture(tmp,cli,model,j,previous,state,base):
    def measure(tmp,cli,env,base,j,previous,state):
        return T["measure"](tmp,cli,dict(env,OS_TIGHT_CACHE="1",OS_CHUNK_DRAIN=str(j["cadence"])),
                            base,j,previous,state)
    return bind(T["capture"],side=side,measure=measure)(tmp,cli,model,j,previous,state,base)


init = bind(P["init"],registration=registration,S=S)
launch = bind(T["launch"],S=S,review=review,validate=validate,marker=marker,capture=capture)
seal = bind(T["seal"],review=review)


if __name__=="__main__":
    os.umask(0o077)
    main = bind(T["main"],init=init,launch=launch,review=review,seal=seal,__doc__=__doc__)
    raise SystemExit(main())
