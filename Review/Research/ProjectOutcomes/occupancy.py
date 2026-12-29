"""Account for recorded M5 processes, without counting waits or attributing GPU busy time."""
from collections import defaultdict
from math import isfinite
import re


def need(test,reason):
    if not test:
        raise ValueError(reason)


def summarize(kind,files,read):
    windows=[]
    unattributed=[]
    def record(start,end,elapsed):
        need(all(type(v) is int for v in (start,end,elapsed)) and 0<start<end and elapsed>0,"invalid clock")
        windows.append((start,end,elapsed))
    if kind=="unrelated-repeat":
        # Parent jobs and interrupted or failed attempts have no new verified interval here.
        done=sorted(p for p in files if re.fullmatch(r"[0-9]+\.json",p))
        need(len(done)<=4 and done==[f"{i:02}.json" for i in range(len(done))],"repeat clock order")
        for i,path in enumerate(done):
            row=read(path)
            need(row["index"]==i and f"{i:02}.started" in files,"unregistered repeat clock")
            record(row["started_ns"],row["ended_ns"],row["elapsed_ns"])
        return dict(windows=windows,undated_ns=[])
    for path in sorted(files):
        if kind in ("follow-up","follow-compile","shuffle-run") and path=="rows.jsonl":
            rows=read(path)
            need(len(rows)==(15 if kind=="shuffle-run" else 3),"incomplete follow-up clock")
            for row in rows:
                a,b=row["start"],row["end"]
                record(a["unix_ns"],b["unix_ns"],b["monotonic_ns"]-a["monotonic_ns"])
        elif kind in ("prefix-device","prefix-joint","private-drain") and path=="steps.json":
            rows=read(path)
            if kind=="private-drain":
                layout=["g64","k32"]
                cases=[(k,o,"retain") for k in layout for o in ("mlx_first","metal_first")]
                cases+=[(k,"metal_first","mutate") for k in layout]
                need([(r["layout"],r["order"],r["mode"]) for r in rows]==cases,
                     "incomplete private mapping sequence")
            elif kind=="prefix-joint":
                need([(r["layout"],r["order"]) for r in rows]==[(k,o) for k in ("g64","k32")
                     for o in ("mlx_first","metal_first")],"incomplete joint mapping sequence")
            else:
                need([row["layout"] for row in rows]==["g64","k32"],"incomplete mapping pair")
            for row in rows:
                a,b=row["start"],row["end"]
                record(a["unix_ns"],b["unix_ns"],b["monotonic_ns"]-a["monotonic_ns"])
        elif kind=="turn-window" and re.fullmatch(r"[01][0-9]\.json",path):
            item=read(path)
            start=item["start"]
            since=start["unix_ns"]-start["monotonic_ns"]
            record(since+item["spawn_ns"],since+item["reaped_ns"],item["reaped_ns"]-item["spawn_ns"])
        elif kind=="pointwise" and path=="records/clock.json":
            c=read(path)
            record(round(c["start_unix"]*1e9),round(c["end_unix"]*1e9),
                   round((c["end_uptime_s"]-c["start_uptime_s"])*1e9))
        elif path=="records/clock.json":
            d=read(path)
            if kind in ("staggered-attention","slab-schedule") and d["exit"]=="launch_error":
                continue
            elapsed=d["elapsed_ns"]
            need(type(elapsed) is int and elapsed>0,"invalid block time")
            unattributed.append(elapsed)
        elif kind=="ac" and path.startswith("records/") and path!="records/plan.json":
            c=read(path)["clock"]
            record(round(c["start_unix"]*1e9),round(c["end_unix"]*1e9),
                   round((c["end_uptime_s"]-c["start_uptime_s"])*1e9))
        elif kind=="activation-counts" and path in {"00.json","01.json"}:
            r=read(path)["process"]
            need(isfinite(r["wall_s"]) and isfinite(r["elapsed_s"]),"bad count interval")
            record(r["spawn_ns"],r["spawn_ns"]+round(r["wall_s"]*1e9),round(r["elapsed_s"]*1e9))
        elif kind in ("timed-state","launch-footprint","tight-cache","chunk-drain") and re.fullmatch(r"0[0-7]\.json",path):
            item=read(path)
            if "failure" in item:
                need("event" not in item,"process on failed launch")
                continue
            r=item["event"]["process"]
            need(isfinite(r["wall_s"]) and isfinite(r["elapsed_s"]),"bad state interval")
            record(r["spawn_ns"],r["spawn_ns"]+round(r["wall_s"]*1e9),round(r["elapsed_s"]*1e9))
        elif kind in ("natural-state","k32-completion","live-budget") and re.fullmatch(r"[0-9]{2}\.json",path):
            entry=read(path)
            if kind=="live-budget":
                entry=entry["event"]["observation"]
            if "event" not in entry:
                need("failure" in entry,"missing natural disposition")
                continue
            event=entry["event"]["clock"]
            if event["status"]!="spawn":
                ns=event["elapsed_ns"]
                need(type(ns) is int and ns>0,"invalid natural duration")
                unattributed.append(ns)
        elif kind=="backend-clocks" and re.fullmatch(r"[0-9]{2}\.json",path):
            entry=read(path)
            if entry.get("reason")=="over_budget":
                need("clock" not in entry,"clock on excluded request")
                continue
            ns=entry["clock"]["elapsed_ns"]
            need(type(ns) is int and ns>0,"invalid observer duration")
            if entry["clock"]["status"]!="spawn":
                unattributed.append(ns)
        elif kind=="receiver-drain" and re.fullmatch(r"0[0-3]\.json",path):
            r=read(path)
            i=len(windows)
            need(path==f"0{i}.json" and type(r["index"]) is int and r["index"]==i and
                 r["events"][0]["receiver_drain"]["arm"]==("base","clear","clear","base")[i],
                 "wrong receiver process order")
            record(r["started_ns"],r["ended_ns"],r["elapsed_ns"])
        elif path=="trace.json" or re.fullmatch(r"[0-9]{2,3}\.json",path):
            r=read(path)
            record(r["started_ns"],r["ended_ns"],r["elapsed_ns"])
        elif path.endswith(".trace.json") or (kind=="dictionary" and path.endswith(".capture.json")):
            r=read(path)
            if kind=="dictionary":
                # A failed clock check has no trustworthy elapsed time.
                review=read(path.replace(".capture.json",".review.json")) if path.replace(".capture.json",".review.json") in files else {}
                if review.get("outcome",{}).get("phase")!="observed":
                    continue
                r=r["trace"]
            # An attempted launch may have failed before the sampler returned.
            if "failed_phase" in r:
                continue
            need(isfinite(r["elapsed_s"]) and isfinite(r["wall_s"]),"bad wall clock")
            record(r["spawn_ns"],r["spawn_ns"]+round(r["wall_s"]*1e9),round(r["elapsed_s"]*1e9))
    if kind=="receiver-drain":
        need(len(windows)==4 and not unattributed,"incomplete receiver process clocks")
    limits={"backend-clocks":40,"natural-state":16,"k32-completion":16,"live-budget":4}
    need(len(unattributed)<=limits.get(kind,1) and not (unattributed and windows),"mixed process clocks")
    if kind in ("history-fragments","affine","contiguous","mixed-issue","half-exact","device","lookup","overlap","producers","word-decode","merge","shuffle","short-rows","g5","rolling","mixed-operands","paired-panels"):
        need(len(unattributed)==1,"missing block time")
    return dict(windows=windows,undated_ns=unattributed)


def combine(bank):
    dated=[]
    undated=[]
    groups=defaultdict(lambda:[0,0])
    for name,(kind,s,_) in bank.items():
        if "occupancy" not in s:
            continue
        sample=s["occupancy"]
        category=("Standard decode probes" if kind in ("merge","shuffle","g5") else
                  "Backend observations" if kind=="backend-clocks" else
                  "Mapping lifetime probes" if kind in ("prefix-device","prefix-joint","private-drain") else
                  "Standard follow-up probes" if kind in ("follow-up","follow-compile","turn-window") else
                  "Matched 16K decoder probes" if kind=="shuffle-run" else
                  "Short attention probes" if kind=="short-rows" else
                  "History attention probes" if kind in ("history-fragments","paired-panels","staggered-attention","slab-schedule") else
                  "Matrix probes" if kind in ("matrix-plan","pointwise","affine","contiguous","mixed-issue","half-exact","device","lookup","overlap","producers","word-decode","locality","rolling","mixed-operands") else
                  "Prompt and projection tests" if kind in ("ac","projections","prefix","prefix-check","activation-counts",
                    "timed-state","launch-footprint","tight-cache","chunk-drain","natural-state","k32-completion","live-budget") else
                  "Retrieval and cache tests" if kind in ("selective","repeat","active-kv","schema",
                    "fast-k32","matched-history","dictionary","list-order","control8k","native-width","positions","panel","query","intervention",
                    "key-regions","early-keys","tail-values","cross-history","question-precision","choice-margin","digit-choice",
                    "current-row","fit-trial","order-robustness","generated-history","layer-history","history-split","older-keys")
                  else "Chat and agent tests")
        for start,end,ns in sample["windows"]:
            dated.append((start,end,name,ns))
            groups[category][0]+=1
            groups[category][1]+=ns
        for ns in sample["undated_ns"]:
            undated.append(ns)
            groups[category][0]+=1
            groups[category][1]+=ns
    dated.sort()
    for a,b in zip(dated,dated[1:]):
        need(b[0]>=a[1],"overlapping measured processes "+a[2]+" and "+b[2])
    total=sum(t[3] for t in dated)+sum(undated)
    return dict(groups=dict(sorted(groups.items())),dated=len(dated),undated=len(undated),total_ns=total)
