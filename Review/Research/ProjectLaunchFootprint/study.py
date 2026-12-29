"""One-shot phase observations of the same eight isolated TimedState requests."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal

HERE = Path(__file__).resolve().parent
STAGE = "73fa3583854dea0dd0d2f3b029be7b0074d7a884086fb1b3bbfa6924fc00a15b"
PREVIOUS = "b94b2be873e89fd4c0e855db27679e0aaff5bc75be67b0ce9d2d56606f2ab584"


def load(p,h):
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=h:
        raise ValueError("Missing frozen driver")
    return runpy.run_path(str(p))


S = load(HERE/"stage.py",STAGE)
T = load(S["PARENT"]/"study.py",PREVIOUS)
bind = S["bind"]
check,same,enc,parse,digest,bounded,sha,LIMIT,NS = (T[k] for k in
    ("check","same","enc","parse","digest","bounded","sha","LIMIT","NS"))
PAGE = 16384
SITES = ("entry setup tokenizer opened wrapped loaded ready reserved prepared prefilled "
         "drained audited serialized scope_exit").split()
LABELS = ("footprint footprint_peak rss rss_peak internal external compressed active cached high "
          "metal file0 file1 allocated used kv_checked").split()
MAPPED = {"opened","ready","prefilled","drained","audited"}
WIRE = b"LAUNCH_FOOTPRINT "
KEYS = tuple(T["reg"]["ORDER"][-2:])
check(len(SITES)==14 and len(LABELS)==16 and all(x.endswith(".safetensors") for x in KEYS),"shape")
check(T["S"]["STAGE_PIN"]==S["T"]["STAGE_PIN"] and T["STAGE"]==S["PREVIOUS"],"parent")


def mapped(sizes):
    check(type(sizes) is list and len(sizes)==2 and
          all(type(x) is int and 10<=x<=8589869056 for x in sizes),"shard sizes")
    return [(v+PAGE-1)//PAGE*PAGE for v in sizes]


def stamps(model):
    info = [T["reg"]["stamp"]((model/k).stat()) for k in KEYS]
    check(info[0][:2]!=info[1][:2],"shard alias")
    return info


def live_inventory(root,slot):
    build = S["inventory"](root,slot)
    model = Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    sizes = [x[2] for x in stamps(model)]
    mapped(sizes)
    return dict(build,shard_bytes=sizes)


def attest(model,binary):
    left = stamps(model)
    live = T["reg"]["inspect"](model,binary)
    check(stamps(model)==left,"shard changed")
    return live


def registration(build):
    check(type(build) is dict and "shard_bytes" in build,"shard registration")
    original = {k:v for k,v in build.items() if k!="shard_bytes"}
    plan = bind(T["registration"],S=S,HERE=HERE,STAGE=STAGE)(original)
    sizes = build["shard_bytes"]
    for j in plan["jobs"]:
        j["mapped_bytes"] = mapped(sizes)
    plan["code"]["parent_study"] = PREVIOUS
    return dict(plan,build=build,study="fresh-g64-launch-footprint-v1",
                source_parent=S["T"]["STAGE_PIN"],extra_flag="OS_LAUNCH_FOOTPRINT=1",
                mapping_order=list(KEYS),sites=SITES,fields=LABELS,page_bytes=PAGE,
                measurement="cold child, preflight-hashed files, MLX peak resets after each opened-through-serialized sample",
                allocation_bound_bytes=None,adaptive_authority=False)


def state_bytes(event,j):
    state = event["state"]
    prefix = (" ".join(j["marker"])+"\n").encode() if j["marker"] else b""
    line = json.dumps({k:state[k] for k in event["side_order"]},separators=(",",":"),allow_nan=False)
    return prefix+T["SIG"]+line.encode()+b"\n"


def footprint_bytes(data):
    return WIRE+json.dumps(data,separators=(",",":"),allow_nan=False).encode()+b"\n"


def wire(raw,j):
    before,tag,body = raw.partition(WIRE)
    check(tag==WIRE and before.endswith(b"\n") and body.count(b"\n")==1,"memory wire")
    memory = parse(body)
    check(footprint_bytes(memory)==tag+body,"noncanonical footprint")
    return T["side"](before,j),memory


def observations(memory,j,event):
    check(type(memory) is list and len(memory)==5,"memory shape")
    schema,page,spans,released,raw = memory
    same([schema,page,spans],[1,PAGE,j["mapped_bytes"]],"wrong mapping span")
    check(type(released) is bool and type(raw) is list and len(raw)==len(SITES),"observation count")
    n = j["n"]
    cursor = {"ready":0,"reserved":0,"prepared":n-1,"prefilled":n,"drained":n+63,"audited":n+63}
    points = {}
    last = 0
    last_fp = last_rss = overhead = 0
    for i,(expected,item) in enumerate(zip(SITES,raw)):
        check(type(item) is list and len(item)==4,"phase shape")
        label,t,u,values = item
        check(label==expected and type(t) is int and type(u) is int and last<=t<u
              and type(values) is list and len(values)==len(LABELS)
              and all(type(x) is int and -1<=x<1<<62 for x in values),"phase or counters")
        d = dict(zip(LABELS,values))
        check(min(values[:4])>0 and min(values[4:7])>=0 and
              d["footprint_peak"]>=max(last_fp,d["footprint"]) and d["rss_peak"]>=max(last_rss,d["rss"]),"task watermark")
        last_fp,last_rss = d["footprint_peak"],d["rss_peak"]
        check((values[7:10]==[-1]*3 if i<3 else min(values[7:10])>=0)
              and (d["metal"]==-1 if i==0 else d["metal"]>=0),"allocator availability")
        for k,length in enumerate(spans):
            observed = d["file"+str(k)]
            check((0<=observed<=length and observed%PAGE==0) if label in MAPPED else observed==-1,
                  "mapping residency")
        expected_cap = 0 if label=="ready" else (j["allocated"] if label in cursor else -1)
        check((d["allocated"],d["used"],d["kv_checked"])==
              (expected_cap,cursor.get(label,-1),240 if label=="prefilled" else 0),"logical cache")
        points[label] = dict(d,start_ns=t,end_ns=u)
        last = u
        overhead += u-t
    a = event["state"]
    turn = a["turn_ns"]
    elapsed = round(event["process"]["elapsed_s"]*NS)
    check(points["setup"]["end_ns"]<=a["setup_ns"]<=points["tokenizer"]["start_ns"]
          and points["ready"]["end_ns"]<=a["ready_ns"]<=turn<=points["reserved"]["start_ns"]
          and points["prefilled"]["end_ns"]<=turn+a["first_ns"]
          and turn+a["drained_ns"]<=points["drained"]["start_ns"]
          and points["drained"]["end_ns"]<=turn+a["returned_ns"]
          and turn+a["audit_end_ns"]<=points["audited"]["start_ns"]
          and last<=elapsed,"phase clock custody")
    check(points["drained"]["footprint_peak"]<=event["footprint"]<=points["audited"]["footprint_peak"],
          "missing original footprint watermark")
    check(points["ready"]["active"]>0 and points["prefilled"]["active"]>0 and
          points["prefilled"]["metal"]>0,"missing allocator or device readings")

    # Endpoints and reset peaks are observations at different instants. A new
    # process watermark locates a rise. A zero rise does not mean zero scratch.
    def interval(first,final):
        start,stop = SITES.index(first),SITES.index(final)
        left,right = points[first],points[final]
        inside = [points[x] for x in SITES[start+1:stop+1]]
        valid = left["active"]>=0
        observed = max([left["active"]]+[max(x["high"],x["active"]) for x in inside]) if valid else None
        return dict(elapsed_ns=right["end_ns"]-left["end_ns"],
                    observed_probe_ns=sum(x["end_ns"]-x["start_ns"] for x in inside),
                    footprint_peak_rise=right["footprint_peak"]-left["footprint_peak"],
                    rss_peak_rise=right["rss_peak"]-left["rss_peak"],
                    active_endpoint_delta=right["active"]-left["active"] if valid else None,
                    cached_endpoint_delta=right["cached"]-left["cached"] if valid else None,
                    metal_endpoint_delta=right["metal"]-left["metal"] if left["metal"]>=0 else None,
                    mlx_peak_observed=observed,
                    mlx_above_endpoints=observed-max(left["active"],right["active"]) if valid else None)
    phases = {name:interval(left,right) for name,left,right in (
        ("validation","entry","setup"),("tokenizer","setup","tokenizer"),
        ("open","tokenizer","opened"),("model_views","opened","wrapped"),
        ("initialize","wrapped","loaded"),("settle","loaded","ready"),
        ("reserve","ready","reserved"),("multirow","reserved","prepared"),
        ("final_prompt","prepared","prefilled"),("generation","prefilled","drained"),
        ("return_audit","drained","audited"),("serialize","audited","serialized"),
        ("scope_exit","serialized","scope_exit"))}
    process = max(event["peak_rss"],event["resident"],event["footprint"],
                  event["process"]["sampled_peak_bytes"],
                  max(max(x["rss"],x["footprint"],x["rss_peak"],x["footprint_peak"]) for x in points.values()))
    high = interval("ready","prefilled")["mlx_peak_observed"]
    return dict(phase_counters=points,intervals=phases,observation_ns=overhead,
                native_entry_through_scope_ns=last,outer_launch_and_reap_residual_ns=elapsed-last,
                peak_process_observation_bytes=process,under_process_cutoff=process<LIMIT,
                process_margin_at_most_bytes=LIMIT-1-process,
                wait4_peak_rss=event["peak_rss"],sampled_peak=event["process"]["sampled_peak_bytes"],
                timed_state_footprint_peak=event["footprint"],timed_state_rss=event["resident"],
                final_task_peak_first_seen={k:next(s for s in SITES if points[s][k]==points["scope_exit"][k])
                                            for k in ("rss_peak","footprint_peak")},
                native_owner_gone_at_scope_exit=released,observed_shard_spans=spans,
                file_resident_bytes={x:v["file0"]+v["file1"] for x,v in points.items() if x in MAPPED},
                max_metal_counter_bytes=max(v["metal"] for v in points.values()),
                max_mlx_high_or_active_bytes=max(max(v["active"],v["high"]) for v in points.values()),
                max_sampled_mlx_cache_bytes=max(v["cached"] for v in points.values()),
                observed_prefill_mlx_above_ready_bytes=high-points["ready"]["active"],
                prefill_mlx_residual_if_all_kv_charged=high-points["ready"]["active"]-j["allocated"],
                disjoint_scratch_bound_bytes=None,allocation_bound_bytes=None)


def validate(event,j,previous,end):
    check(type(event) is dict and "memory" in event,"missing measurements")
    memory = event["memory"]
    old = {k:v for k,v in event.items() if k!="memory"}
    prefix = state_bytes(old,j)
    check(digest(prefix+footprint_bytes(memory))==old["stderr_sha256"],"wire digest")
    old["stderr_sha256"] = digest(prefix)
    row,finish = T["validate"](old,j,previous,end)
    row["memory"] = observations(memory,j,event)
    if not row["memory"]["under_process_cutoff"]:
        row["issues"].append("native_memory_peak")
    return row,finish


def capture(tmp,cli,model,j,previous,state,base):
    # Keep the frozen sampler, terminal polling, process clocks and scoring.
    logs = []
    def side(raw,job):
        a,b = wire(raw,job)
        logs.append(b)
        return a
    def measure(tmp,cli,env,base,j,previous,state):
        env = dict(env,OS_LAUNCH_FOOTPRINT="1")
        return T["measure"](tmp,cli,env,base,j,previous,state)
    event,start,end = bind(T["capture"],side=side,measure=measure)(tmp,cli,model,j,previous,state,base)
    check(len(logs)==1,"missing memory trace")
    return dict(event,memory=logs[0]),start,end


def pairs(rows,plan):
    """Only complete, individually verified pairs. Never pool the two processes."""
    reports = []
    for i in range(0,len(rows)-1,2):
        pair = rows[i:i+2]
        if any(r["issues"] for r in pair):
            continue
        jobs = plan["jobs"][i:i+2]
        check(jobs[0]["prompt"]==jobs[1]["prompt"] and {j["arm"] for j in jobs}=={"original","current"},
              "unexpected pairing")
        stats = {j["arm"]:r["memory"] for j,r in zip(jobs,pair)}
        a,b = stats["original"],stats["current"]
        fields = ("peak_process_observation_bytes","sampled_peak","wait4_peak_rss",
                  "max_mlx_high_or_active_bytes","max_sampled_mlx_cache_bytes","max_metal_counter_bytes",
                  "observed_prefill_mlx_above_ready_bytes")
        delta = {k:b[k]-a[k] for k in fields}
        reports.append(dict(n=jobs[0]["n"],document=jobs[0]["document"],first=jobs[0]["arm"],
                            allocated_bytes=pair[0]["allocated_bytes"],active_bytes=pair[0]["active_bytes"],
                            paired_correct_fields=[r["correct_positions"] for r in pair],
                            current_minus_original_bytes=delta))
    return reports


def review(root,pin,pending=False):
    plan,files,doc = bind(T["review"],registration=registration,validate=validate)(root,pin,pending)
    doc.update(disposition="NotBounded",allocation_bound_bytes=None,model_ownership_attested=False,
               phase_fields=LABELS,shard_bytes=plan["build"]["shard_bytes"],
               matched_pairs=pairs(doc["rows"],plan),linked_timed_state=None,
               disjoint_scratch_bound_bytes=None,process_cutoff_exclusive_bytes=LIMIT)
    return plan,files,doc


def link(root,pin,evidence,prior,prior_pin,prior_evidence):
    """Authenticate both entire panels. Keep scores, clocks and memory arms separate."""
    check(all(sha(x) for x in (pin,evidence,prior_pin,prior_evidence)),"four independent digests required")
    fresh,files,doc = review(Path(root).absolute(),pin)
    old,old_files,prev = T["review"](Path(prior).absolute(),prior_pin)
    check(doc["evidence"]==evidence and prev["evidence"]==prior_evidence and
          all(x["complete"] and x["verified"]==8 and x["failure"] is None and
              not x["adaptive_authority"] and not x["release_qualified"] for x in (doc,prev)),"incomplete link")
    for k in ("ac","host","checkpoint","tokenizer","command","forced","reuse"):
        same(fresh[k],old[k],"different profile")
    check(not (set(fresh["build"]["binaries"].values()) & set(old["build"]["binaries"].values())),
          "same executable cannot represent both studies")
    for i,(new,prior_job) in enumerate(zip(fresh["jobs"],old["jobs"])):
        def identity(job):
            return {k:v for k,v in job.items() if k not in ("binary","mapped_bytes")}
        same(identity(new),identity(prior_job),"wrong prior request")
        key = f"{i:02}.json"
        first = parse(bounded(Path(root)/key,files[key]))["event"]
        second = parse(bounded(Path(prior)/key,old_files[key]))["event"]
        for k in ("prompt_sha256","token_ids","correct_positions","exact_answer","allocated_bytes","cache_bits","reused"):
            same(first[k],second[k],"different prior outputs")
        for k in sorted(T["FIELDS"]-set(T["CLOCKS"])):
            same(first["state"][k],second["state"][k],"different prior state "+k)
    doc["linked_timed_state"] = dict(pin=prior_pin,evidence=prior_evidence,matched_jobs=8,
                                    matched_ids=512,matched_active_digests=8,matched_prompt_digests=8)
    return doc


# Keep every queue, attestation, consume-once, interruption and seal rule of the parent.
context = dict(S=dict(S,inventory=live_inventory),reg=dict(T["reg"],inspect=attest))
init = bind(T["init"],registration=registration,**context)
launch = bind(T["launch"],review=review,validate=validate,capture=capture,**context)
seal = bind(T["seal"],review=review)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    for k in ("init","run","status","seal","replay"):
        cmd = commands.add_parser(k)
        cmd.add_argument("folder",type=Path)
        if k in ("init","run"):
            cmd.add_argument("--pbench",type=Path,required=True)
            cmd.add_argument("--slot",type=Path,required=True)
        if k!="init":
            cmd.add_argument("--pin",required=True)
        if k=="run":
            cmd.add_argument("--index",type=int,choices=range(8),required=True)
        if k=="seal":
            cmd.add_argument("--out",type=Path,required=True)
        if k=="replay":
            cmd.add_argument("--evidence",required=True)
            cmd.add_argument("--timed",nargs=3,metavar=("SEALED","REGISTRATION","EVIDENCE"))
    a = parser.parse_args()
    if a.action=="init":
        print(init(a))
        return 0
    if a.action=="run":
        def stop(*_):
            raise InterruptedError()
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,stop)
        doc = launch(a)
    elif a.action=="seal":
        doc = seal(a.folder,a.pin,a.out)
    elif a.action=="replay" and a.timed:
        doc = link(a.folder,a.pin,a.evidence,*a.timed)
    else:
        doc = review(a.folder,a.pin,pending=a.action=="status")[2]
        if a.action=="replay":
            check(doc["evidence"]==a.evidence,"evidence mismatch")
    print(enc(doc).decode(),end="")
    return int(doc["failure"] is not None)


if __name__=="__main__":
    os.umask(0o077)
    raise SystemExit(main())
