"""Staggered arrival screen and a separate, pre-registered 100-pair confirmation.

One chat interrupt per cold first-chunk prefill in a loaded model. This is
a narrow responsiveness experiment, not the percentile of a deployed chat.
Existing single-arrival schedules and evaluators stay frozen.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
from statistics import median

here = Path(__file__).resolve().parent
pilot = runpy.run_path(str(here/"layer_chat.py"))
ref,work,classic,verify = (pilot[k] for k in ("ref","work","classic","verify"))
check,parse,fields,compact,positive = (classic[k] for k in ("check","parse","fields","compact","positive"))
size = 8192
cohort = (61,349,585,898,1137,1446)
modes = ("alone","chunk","two","one")
# Rotate order and reverse it. Each method precedes each other method
# exactly three times in the six independent, unselected blocks.
rotations = [modes[i:]+modes[:i] for i in range(3)]
rotations += [r[::-1] for r in rotations]
TRACE = set("attempted binary_sha256 command elapsed_s missed power_end power_start sampled_peak_bytes samples swapouts wall_s".split())


def command(method,ms):
    if method=="alone":
        return ["chat-alone","ticket"]
    argument = f"arrival-{ms}/" + ("layer1/" if method=="one" else "") + "ticket"
    return ["chat-yield" if method=="chunk" else "chat-layer","agent_a","agent_b",argument]


def stagger(block):
    # Latin shifts avoid a fixed relationship between order and time of arrival.
    # Each of ten arrival strata contributes ten distinct values, one per block.
    values = [(k,57+140*k+14*((3*k+block)%10)) for k in range(10)]
    return sorted(values,key=lambda pair:sha256(f"first-chunk/v1/{block}/{pair[0]}".encode()).digest())


def schedule():
    result = {}
    for i,ms in enumerate(cohort):
        jobs = [(m,ms) for m in rotations[i]]
        result[f"screen-{i}"] = jobs
    for method in ("one","two"):
        for block in range(10):
            jobs = []
            for k,ms in stagger(block):
                pair = ("alone",method)
                if (k+block)%2:
                    pair = pair[::-1]
                jobs += [(m,ms) for m in pair]
            result[f"{method}-{block}"] = jobs
    return result


plans = schedule()


def commands(phase):
    jobs = [command(method,ms) for method,ms in plans[phase]]
    control = [["chat-control","ticket"]]
    return (jobs+control) if int(phase[-1])%2 else (control+jobs)


def checks_clock(tasks,ms):
    a,b,t = (tasks[k] for k in ref["LABELS"])
    ref["clock"](a,False,a)
    ref["clock"](b,False,a)
    for k in ("entry_from_spawn_s","request_from_spawn_s"):
        fields(t,"base",**{k:a[k]})
    fields(t,"ticket arrival",arrived_s=ms/1000,spawn_visible_s=None)
    for k in ("started_s","queue_s","first_s","last_s","visible_s","ttft_s","total_s"):
        check(positive(t[k]) or (k=="queue_s" and type(t[k]) in (int,float) and t[k]==0),
              "invalid time")
    x = t["arrived_s"]
    check(a["started_s"] < x <= t["started_s"] < t["first_s"] < t["last_s"] < a["first_s"],
          "failed to interrupt prefill")
    check(t["queue_s"]==t["started_s"]-x and t["ttft_s"]==t["first_s"]-x
          and t["total_s"]==t["last_s"]-x and t["ttft_s"]<=t["visible_s"]<=t["total_s"],
          "mixed time origins")


def receipt(tasks,step):
    a,b,t = (tasks[k] for k in ref["LABELS"])
    polls = t["layer_events"]
    check(type(polls) is list and 1<=len(polls)<=38//step, "missing layer evidence")
    prev = a["started_s"]
    for j,item in enumerate(polls,1):
        check(type(item) is dict and set(item)=={"completed_layers","kv_layers","ready_s"}, "event")
        fields(item,"poll",completed_layers=step*j,kv_layers=step*j+1)
        stamp = item["ready_s"]
        check(positive(stamp) and prev<stamp<=t["started_s"] and
              (stamp>=t["arrived_s"])==(j==len(polls)),"missed the first eligible group")
        prev = stamp
    fields(t,"pickup",started_s=prev,boundary=0,paused_bytes=8704*classic["ROW"],layer=step*len(polls))
    check(positive(t["resumed_s"]) and t["last_s"]<=t["resumed_s"]<a["first_s"]
          and a["last_s"]<=b["started_s"],"background work did not finish after service")


def quantile95(values):
    return sorted(values)[math.ceil(len(values)*.95)-1]


def summary(trials):
    # Each row here represents one completed chat, with two background
    # requests on loaded trials. No percentile in the six-block screen.
    groups = {}
    for name in dict.fromkeys(row["method"] for row in trials if row["method"]!="control"):
        rows = [r for r in trials if r["method"]==name]
        visible = [r["visible_s"] for r in rows]
        seconds = sum(r["finish_s"] for r in rows)
        work_done = len(rows)*(1 if name=="alone" else 3)
        groups[name] = dict(n=len(rows),median_s=median(visible),max_s=max(visible),min_s=min(visible),
                            max_queue_s=max(r["queue_s"] for r in rows),median_finish_s=median(r["finish_s"] for r in rows),
                            tasks=work_done,correct=sum(r["correct"] for r in rows),forced_tps=64*work_done/seconds,
                            correct_per_minute=60*sum(r["correct"] for r in rows)/seconds,
                            peak_bytes=max(r["peak_bytes"] for r in rows),
                            missed_polls=sum(r["missed"] for r in rows),
                            unclassified_poll_misses=sum(r["other_missed_polls"] for r in rows),
                            p95_s=quantile95(visible) if len(visible)>=100 else None)
    return groups


def review(trials,study):
    result = summary(trials)
    gate = all(row["tasks"]==row["correct"] and row["peak_bytes"]<12<<30 and not row["other_missed_polls"]
               for row in trials)
    decision = dict(eligible=gate,selected=None,p95_gate=None)
    if study=="screen":
        if set(result)!=set(modes) or any(v["n"]!=6 for v in result.values()):
            return result,dict(decision,eligible=False)
        baseline = result["chunk"]
        wins = []
        for name in ("one","two"):
            group = result[name]
            slower = [r["visible_s"] for r in trials if r["method"]=="chunk"]
            faster = [r["visible_s"] for r in trials if r["method"]==name]
            if gate and all(x<y for x,y in zip(faster,slower,strict=True)) and (
                group["median_finish_s"]<=1.05*baseline["median_finish_s"]):
                wins.append(name)
        if wins:
            decision["selected"] = min(wins,key=lambda m:(result[m]["max_s"],result[m]["median_s"],m))
    else:
        control = result["alone"]
        loaded = result[study]
        if loaded["n"]==control["n"]==100:
            ratio = loaded["p95_s"]/control["p95_s"]
            decision.update(p95_ratio=ratio,p95_gate=gate and ratio<=1.10,
                            interpretation="nearest ranks, 95th of 100 visible waits per method")
            # Preserve ten block medians and ten leave-one-block-out ratios
            # to see sensitivity to a bad run. These are not confidence bounds.
            blocks = []
            for block in range(10):
                p = f"{study}-{block}"
                def times(method,in_block):
                    return [r["visible_s"] for r in trials
                            if r["method"]==method and (r["phase"]==p)==in_block]
                blocks.append(dict(block=block,alone_median_s=median(times("alone",True)),
                                   loaded_median_s=median(times(study,True)),
                                   p95_ratio_without=quantile95(times(study,False))/quantile95(times("alone",False))))
            decision["sensitivity"] = blocks
        else:
            decision["eligible"] = False
    return result,decision


def replay(controls,folders,tokenizer,pin=None):
    tok = work["tokenizer"](tokenizer)
    ticket = tok.encode(ref["TICKET"], add_special_tokens=False).ids
    check(len(ticket)==41 and sha256(b"".join(t.to_bytes(4,"little") for t in ticket)).hexdigest()
          ==ref["TICKET_PIN"],"unexpected ticket")
    index = verify["fixture"](tok,work["FROZEN"])
    evidence, fingerprints, all_rows = {},{},[]
    n,label,binary,baseline,traces = classic["load_phase"](Path(controls),evidence)
    check((n,label)==(size,"controls"),"wrong fresh suite")
    base = classic["replay"](n,{label:(baseline,traces)},binary,index,tok,fingerprints)
    check(not base["failures"] and not base["missing_memory"] and base["sampled_below_12_gib"] and
          base["fresh_cases"]==4 and base["power"]==["AC Power"],"missing controls")
    fresh = {r["case"]:r for r in baseline}
    check(all(ref["quality"](r,tok,index) for r in baseline),"incorrect baseline")
    selected = set()
    for folder in sorted(map(Path,folders)):
        def read(name):
            content = (folder/name).read_bytes()
            evidence[folder.name+"/"+name] = sha256(content).hexdigest()
            return content
        plan = parse(read("plan.json"))
        phase = plan["phase"]
        check(phase in plans and phase not in selected and folder.name==f"{size}-{phase}","unregistered phase")
        selected.add(phase)
        specs = commands(phase)
        want = dict(phase=phase,size=size,schedule=specs,binary_sha256=binary,driver_sha256=ref["DRIVER"],
                    platform=classic["HOST"],model=work["prior"]["PROFILE"],manifest_sha256=verify["MANIFEST_PIN"],
                    cache_policy="warm files, new process for each command")
        check(compact(want)==compact(plan),"plan changed")
        stems = [f"{folder.name}-{i:02}" for i in range(len(specs))]
        check(sorted(p.name for p in folder.glob("*.trace.json"))==[k+".trace.json" for k in stems],"missing trace")
        rows = [parse(line) for line in read("results.jsonl").splitlines()]
        check(len(rows)==sum(len(s)-1 for s in specs),"unexpected row count")
        controls_here = [r for r in rows if r["route"]=="chat-control"]
        check(len(controls_here)==1,"no reference")
        ref["ensure_same"](controls_here[0],fresh.setdefault("ticket",controls_here[0]))
        pairs = iter(plans[phase])
        for spec,stem in zip(specs,stems,strict=True):
            route = spec[0]
            method,ms = ("control",0) if route=="chat-control" else next(pairs)
            solo = len(spec)==2
            usage = ref["allocations"]("chat-yield" if route=="chat-layer" else route,n,6144)
            tasks,ok,first = {},0,rows[0]
            for j,item in enumerate(spec[1:]):
                name = item.split("/")[-1]
                r = rows.pop(0)
                keys = ref["ROW_KEYS"]
                if name=="ticket" and method!="control":
                    keys = keys|{"boundary"}
                    if route=="chat-layer":
                        keys = keys|pilot["extra"]
                check(set(r)==keys,"wrong trace keys")
                fields(r,stem,run=f"{stem}-{j}",case=name,route=route,sequence=j,size=n,
                       audit=True,cancelled=False,allocated_bytes=usage[name],reused=6144 if name=="agent_b" else 0,
                       prompt_sha256=ref["TICKET_PIN"] if name=="ticket" else index[n,name]["sha256"],
                       cache_bytes=((41 if name=="ticket" else n)+63)*classic["ROW"])
                ref["ensure_same"](r,fresh[name])
                check(fingerprints.setdefault(r["cache_sha256"],r["prompt_sha256"])==r["prompt_sha256"],"cache crossover")
                ok += int(ref["quality"](r,tok,index))
                tasks[name] = r
            if solo:
                ref["clock"](first,True,first)
            else:
                checks_clock(tasks,ms)
            if route=="chat-layer":
                receipt(tasks,1 if method=="one" else 2)
            else:
                ref["ordering"](route,tasks,2048)
            end = max(r["last_s"] for r in tasks.values())
            trace = parse(read(stem+".trace.json"))
            check(set(trace)==TRACE,"unexpected metadata")
            proc = classic["process"](trace,spec,binary,first["request_from_spawn_s"]+end)
            check(proc["samples"] and proc["power"]=="AC Power","measurement missing")
            t = tasks["ticket"]
            all_rows.append(dict(phase=phase,method=method,pair_ms=ms,arrival_s=t["arrived_s"],queue_s=t["queue_s"],
                                 visible_s=t["visible_s"],finish_s=end,peak_bytes=proc["sampled_peak_bytes"],
                                 matched=0 if method=="control" else 64*len(tasks),correct=ok,tasks=len(tasks),
                                 missed=proc["missed_polls"],other_missed_polls=proc["other_missed_polls"],
                                 layer=t.get("layer"),process_s=proc["elapsed_s"]))
    studies = set(k.split("-")[0] for k in selected)
    check(len(studies)==1,"different studies")
    study, = studies
    pending = sorted(k for k in plans if k.startswith(study+"-") and k not in selected)
    checksum = sha256((compact(evidence)+"\n").encode()).hexdigest()
    check(pin is None or pin==checksum,"changed evidence")
    groups,decision = review(all_rows,study)
    return dict(schema=1,release_qualified=False,binary_sha256=binary,evidence_sha256=checksum,files=evidence,
                study=study,pending=pending,results=groups,decision=decision,trials=all_rows,
                matched_ids=sum(r["matched"] for r in all_rows),matching_caches=sum(r["matched"]//64 for r in all_rows),
                scope="Simulated arrivals in the first chunk of a new 8K request alongside a second queued agent. "
                      "The chat is the same 41-ID private request in each fresh process. Files were warm.")


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="action",required=True)
    run = subs.add_parser("run")
    run.add_argument("fixtures",type=Path)
    run.add_argument("directory",type=Path)
    run.add_argument("phase",choices=sorted(plans))
    run.add_argument("--binary",type=Path,required=True)
    read = subs.add_parser("replay")
    read.add_argument("controls",type=Path)
    read.add_argument("folders",nargs="+",type=Path)
    read.add_argument("--tokenizer",type=Path,required=True)
    read.add_argument("--pin")
    args = ap.parse_args()
    os.umask(0o077)
    if args.action=="run":
        driver = ref["load_driver"]()
        driver.PROBE = args.binary.resolve()
        driver.SEQUENCES[args.phase] = commands(args.phase)
        driver.campaign(args.fixtures.resolve(),args.directory.resolve(),size,args.phase)
    else:
        print(json.dumps(replay(args.controls,args.folders,args.tokenizer,args.pin),indent=2,allow_nan=False))
