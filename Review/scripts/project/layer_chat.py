"""8K study of bounded layer preemption. The original chat audit remains frozen.

Run two orders with fresh, private controls using the identical binary. Every
comparison is local to this configuration. This screen cannot estimate p95.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from statistics import median

src = Path(__file__).resolve().parent
ref = runpy.run_path(str(src/"chat.py"))
classic, check, parse, fields = (ref[k] for k in ("classic", "check", "parse", "fields"))
work, verify = classic["work"], classic["verify"]
size = 8192
matrix = [("chat-control", "ticket"), ("chat-alone", "ticket"),
          ("chat-yield", *ref["LABELS"]), ("chat-layer", *ref["LABELS"])]
orders = {"layer-forward": matrix, "layer-reverse": matrix[::-1]}
extra = {"layer", "layer_events", "paused_bytes", "resumed_s"}


def prove_boundary(tasks):
    a, b, t = (tasks[name] for name in ref["LABELS"])
    events = t["layer_events"]
    check(type(t["resumed_s"]) in (int, float) and type(events) is list and 0 < len(events) <= 19, "missing layer boundaries")
    prior = a["started_s"]
    for i, entry in enumerate(events, 1):
        check(isinstance(entry, dict) and set(entry) == {"ready_s","completed_layers","kv_layers"}, "changed boundary schema")
        fields(entry, "layer sequence", completed_layers=2*i, kv_layers=2*i+1)
        stamp = entry["ready_s"]
        check(type(stamp) in (int,float) and prior < stamp <= t["started_s"], "invalid ready time")
        check((stamp >= t["arrived_s"]) == (i == len(events)), "missed or premature service opportunity")
        prior = stamp
    fields(t, "partial-layer receipt", layer=2*len(events), boundary=0,
           paused_bytes=(6144+2560)*classic["ROW"])
    check(t["started_s"] == prior and t["visible_s"] is not None and a["started_s"] < t["arrived_s"] and
          t["last_s"] <= t["resumed_s"] < a["first_s"] and a["last_s"] <= b["started_s"],
          "unproven pause and resume order")


def replay(controls, folders, tokenizer, pin=None):
    tok = work["tokenizer"](tokenizer)
    ticket = tok.encode(ref["TICKET"], add_special_tokens=False).ids
    check(len(ticket) == 41 and sha256(b"".join(t.to_bytes(4,"little") for t in ticket)).hexdigest()
          == ref["TICKET_PIN"], "ticket drift")
    index = verify["fixture"](tok, work["FROZEN"])
    evidence, fingerprints = {}, {}
    n, label, binary, rows, traces = classic["load_phase"](Path(controls), evidence)
    check(n == size and label == "controls", "expected 8192 fresh controls")
    control = classic["replay"](n, {label:(rows,traces)}, binary, index, tok, fingerprints)
    check(not control["failures"] and not control["missing_memory"] and control["fresh_cases"] == 4 and
          control["single_power_source"] and control["sampled_below_12_gib"], "incomplete controls")
    power, = control["power"]
    fresh = {row["case"]: row for row in rows}
    check(all(ref["quality"](row,tok,index) for row in rows), "failed reference answer")
    cap = index[n,"agent_a"]["project_tokens"]
    check(cap == 6144 and index[n,"agent_a"]["width"] == 2048, "geometry drift")
    plans, trials = {}, []
    for folder in map(Path,folders):
        def read(name):
            raw = (folder/name).read_bytes()
            evidence[folder.name+"/"+name] = sha256(raw).hexdigest()
            return raw
        plan = parse(read("plan.json"))
        order = plan["phase"]
        check(order in orders and order not in plans and folder.name == f"{n}-{order}", "unknown order")
        expected = orders[order]
        wanted = dict(phase=order,size=n,schedule=expected,binary_sha256=binary,driver_sha256=ref["DRIVER"],
                      platform=classic["HOST"],model=work["prior"]["PROFILE"],manifest_sha256=verify["MANIFEST_PIN"],
                      cache_policy="warm files, new process for each command")
        check(classic["compact"](plan)==classic["compact"](wanted), "unexpected trial registration")
        stems = [f"{folder.name}-{i:02}" for i in range(len(expected))]
        check(sorted(p.name for p in folder.glob("*.trace.json")) == [s+".trace.json" for s in stems],
              "wrong captures")
        commands = [parse(raw) for raw in read("results.jsonl").splitlines()]
        check(len(commands)==sum(len(spec)-1 for spec in expected), "incomplete order")
        plans[order] = commands, [(s, parse(read(s+".trace.json"))) for s in stems]
    checksum = sha256((classic["compact"](evidence)+"\n").encode()).hexdigest()
    check(plans and (pin is None or checksum == pin), "missing or changed evidence")
    for order, schedule in orders.items():
        if order not in plans:
            continue
        commands, traces = plans[order]
        refs = [r for r in commands if r["route"] == "chat-control"]
        check(len(refs)==1, "missing chat reference")
        ref["ensure_same"](refs[0], fresh.setdefault("ticket",refs[0]))
        for spec, (stem,trace) in zip(schedule,traces,strict=True):
            route, *names = spec
            layer = route == "chat-layer"
            usage = ref["allocations"]("chat-yield" if layer else route, n, cap)
            tasks, ok, first = {}, 0, commands[0]
            for j,name in enumerate(names):
                r = commands.pop(0)
                ticket = name == "ticket"
                keys = ref["ROW_KEYS"] | ({"boundary"} if ticket and route != "chat-control" else set())
                check(set(r) == keys | (extra if layer and ticket else set()), "incorrect fields")
                fields(r,stem,run=f"{stem}-{j}",case=name,route=route,sequence=j,size=n,
                       audit=True,cancelled=False,allocated_bytes=usage[name],reused=cap if name=="agent_b" else 0,
                       prompt_sha256=ref["TICKET_PIN"] if ticket else index[n,name]["sha256"],
                       cache_bytes=((41 if ticket else n)+63)*classic["ROW"])
                ref["ensure_same"](r,fresh[name])
                check(fingerprints.setdefault(r["cache_sha256"],r["prompt_sha256"]) == r["prompt_sha256"],
                      "cache reused for unrelated request")
                ref["clock"](r,len(names)==1,first)
                ok += int(ref["quality"](r,tok,index))
                tasks[name] = r
            if layer:
                prove_boundary(tasks)
            else:
                ref["ordering"](route,tasks,2048)
            end = max(r["last_s"] for r in tasks.values())
            proc = classic["process"](trace,list(spec),binary,first["request_from_spawn_s"]+end)
            check(proc["samples"] and proc["power"]==power,"missing measurements or changed power")
            t = tasks["ticket"]
            trials.append(dict(order=order, route=route, queue_s=t["queue_s"],visible_s=t["visible_s"],
                               last_s=end, correct=ok, tasks=len(tasks), layer=t.get("layer"), peak_bytes=proc["sampled_peak_bytes"],
                               missed=proc["missed_polls"], matched=0 if route=="chat-control" else 64*len(tasks),
                               correct_per_minute=60*ok/end, forced_tps=64*len(tasks)/end,
                               agent_first_s=[r["first_s"] for name,r in tasks.items() if name!="ticket"]))
    med = {route:median(r["visible_s"] for r in trials if r["route"] == route) for route,*_ in matrix}
    return dict(status="pilot",release_qualified=False,binary_sha256=binary,evidence_sha256=checksum,
                files=dict(sorted(evidence.items())),orders_pending=sorted(set(orders)-set(plans)),power=power,
                matched_ids=sum(r["matched"] for r in trials),matching_caches=sum(r["matched"]//64 for r in trials),
                peak_below_12_gib=control["sampled_below_12_gib"] and all(r["peak_bytes"] < 12<<30 for r in trials),
                visible_median_s=med,trials=trials,scope="Screen only, a single artificial arrival time. No p95 claim.")


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="command",required=True)
    launch = subs.add_parser("run")
    launch.add_argument("fixtures",type=Path)
    launch.add_argument("folder",type=Path)
    launch.add_argument("phase",choices=sorted(orders))
    launch.add_argument("--binary",type=Path,required=True)
    read = subs.add_parser("replay")
    read.add_argument("controls",type=Path)
    read.add_argument("folders",nargs="+",type=Path)
    read.add_argument("--tokenizer",type=Path,required=True)
    read.add_argument("--pin")
    args = ap.parse_args()
    os.umask(0o077)
    if args.command=="run":
        driver = ref["load_driver"]()
        driver.PROBE = args.binary.resolve()
        driver.SEQUENCES.update(orders)
        driver.campaign(args.fixtures.resolve(),args.folder.resolve(),size,args.phase)
    else:
        print(json.dumps(replay(args.controls,args.folders,args.tokenizer,args.pin),allow_nan=False,indent=2))
