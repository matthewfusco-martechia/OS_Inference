"""Offline, matched first-correct cost accounting. No engine or tokenizer dependencies."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

BANK = Path(__file__).resolve().parents[2]/"Review/docs/prefill/project-cycle2/evidence"
PINS = {
    "k32-02": "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b",
    "control8k-01": "e51f8fac63c943c1d8d413f296a1ab294a284bf9a5f0cc19a56549ded4692aca",
    "fast-k32-02": "80c1c38600a6c07146e4125ee11d45cd8d02fafcfa0161baf6499b8231d014a1",
}
CHECKPOINT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
INPUTS = "f85340c247cd155528ea8df23acb9f041ea527e8420085ff2e897181c7b937cd"
HOST = dict(device="Apple M5 Pro", ram=48 << 30, os="27.2")
LIMIT = 12 << 30
NS = 10**9
STOPS = (151643,151645)
COUNTS = dict(zip(PINS, (18,20,16)))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def enc(obj):
    return json.dumps(obj,allow_nan=False,sort_keys=True,separators=(",",":")).encode()


def sha(data):
    return sha256(data).hexdigest()


def digest(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}",s) and s!="0"*64


def number(x):
    return type(x) is int and x>0


def ns(x):
    require(type(x) in (int,float) and math.isfinite(x) and 0<x<1200,"bad duration")
    return round(x*NS)


def read(path,pin):
    require(digest(pin) and path.absolute()==path.resolve() and path.is_file()
            and 0<path.stat().st_size<8<<20,"archive path or pin")
    b=path.read_bytes()
    require(sha(b)==pin,"archive digest")
    return json.loads(b)


def publication(folder,pin):
    folder=Path(folder)
    idx=read(folder/"index.json",pin)
    study,files=idx["study"],idx["files"]
    require(idx["schema"]==1 and files["plan.json"]==study["pin"]
            and sha(enc(files)+b"\n")==study["evidence"],"evidence seal")
    require(set(files)=={p.name for p in (folder/"data").iterdir()} and
            all(re.fullmatch(r"plan\.json|\d\d\.(?:(?:attempt|result|trace)\.json|outer|started|json)",k)
                for k in files),"inventory")
    rec={key:read(folder/"data"/key,h) for key,h in files.items()}
    doc=read(folder/"verified.json",idx["report_sha256"])
    read(folder/"summary.json",idx["summary_sha256"])
    plan=rec["plan.json"]
    require(plan["host"]==HOST and plan["checkpoint"]==CHECKPOINT and
            sha(enc(plan["inputs"]))==INPUTS,"device or checkpoint")
    return study,files,rec,doc


def forced(name, bundle):
    """Use authenticated parent scores. Never inflate the redacted original stdout."""
    study,files,rec,doc=bundle
    plan,pin=rec["plan.json"],study["pin"]
    require(study["stopped"] is False and doc["complete"] is True and not doc["failures"]
            and doc["plan_sha256"]==pin and doc["evidence_sha256"]==study["evidence"]
            and doc["release_qualified"] is False and len(plan["jobs"])==COUNTS[name]
            and len(files)==3*COUNTS[name]+1,"incomplete fixed study")
    rows=[]
    prev,end=pin,0
    for i,j in enumerate(plan["jobs"]):
        k=f"{i:02}."
        t,x=rec[k+"trace.json"],rec[k+"result.json"]
        n,g=j["n"],j["group"]
        kv="K32" if g=="k32" else "G64"
        prompt=j["prompt_file_sha256"]
        binary=plan["binary"] if name=="fast-k32-02" else plan["registered_cli"][str(g)]
        require(rec[k+"attempt.json"]==dict(index=i,plan=pin,previous=prev)
                and i==t["index"]==j["index"] and t["previous_sha256"]==prev
                and t["checkpoint_sha256"]==CHECKPOINT and t["binary_sha256"]==binary
                and digest(prompt) and t["command"]==j["command"] and t["spawn_ns"]>end
                and n in (8192,32704) and g in (64,"g64","k32"),"slot join")
        prev,end=files[k+"trace.json"],t["spawn_ns"]+ns(t["wall_s"])
        ids=x["token_ids"]
        require(x["text"] is x["prompt_ids"] is None and len(ids)==64 and
                all(type(v) is int and 0<=v<151936 for v in ids)
                and x["kv_group_size"]==(64 if kv=="G64" else {"key":32,"value":64})
                and x["kv_bits"]==4 and x["reused_tokens"]==0 and x["prefill_step"]==2048
                and x["kv_allocated_bytes"]==j["allocated"],"forced profile")
        first,text,wall=ns(x["ttft_s"]),ns(x["first_text_s"]),ns(t["elapsed_s"])
        last=first+ns(63/x["decode_tps"])
        require(first<=text<=last<=wall and abs(wall-ns(t["wall_s"]))<=10**8,"clock order")
        sampled=t["sampled_peak_bytes"]
        stamps=[0]+[ns(q["seconds"]) for q in t["samples"]]+[ns(q) for q in t["missed"]]+[wall]
        require(t["power_start"]==t["power_end"]=="AC Power" and
                t["preflight_swapouts"]==t["swapouts"]==0 and len(t["samples"])>=2 and
                len(t["missed"])==int(t["exit_poll"])<=1 and
                (not t["exit_poll"] or wall-stamps[-2]<NS//2) and
                all(0<=b-a<=1_500_000_000 for a,b in zip(stamps,stamps[1:])),
                "power, swap or sampling guard")
        audit=j.get("audit",False)
        clocks=dict(engine_first_id=first,engine_first_text=text,engine_to_id64=last,
                    generation_2_64=last-first,process=wall,outside_forced=wall-last)
        active=None
        if name=="k32-02":
            pair=doc["pairs"][i//2]
            s=pair["candidate" if kv=="K32" else "control"]
            mode="reference"
            require((pair["n"],pair["name"],s["group"])==(n,j["name"],g)
                    and not s["foreign_markers"] and s["visible"] is True
                    and s["elapsed_s"]==t["elapsed_s"] and s["ttft_s"]==x["ttft_s"]
                    and ns(s["forced_completion_s"])==last,"width comparison")
        else:
            route=t["route"]
            active=route["active_kv"]
            require(t["exit_code"]==0 and route["audit"] is audit and (active is not None)==audit
                    and route["prompt_sha256"]==prompt and route["n"]==n,"route")
            if name=="control8k-01":
                r=doc["cases"][i]
                s,mode=r["score"],j["mode"]
                require(r["index"]==i and r["cell"]==j["cell"] and not r["failures"] and
                        route["mode"]==mode==r["mode"] and route["profile"]==g==r["arm"]
                        and route["calls"]==(1092 if mode=="packed" else 0)
                        and s["predictions_sha256"]==j["anchor_sha256"] and
                        s["diagnostics"]["visible"] is True and r["peak_bytes"]==sampled,"8K join")
                setup,ready,turn,returned=(route[f+"_ns"] for f in ("setup","ready","turn","returned"))
                require(0<setup<ready<=turn<turn+last<=returned<=wall,"setup timeline")
                clocks.update(entry_to_turn=turn,session_init=ready-setup,
                              id64_to_return=returned-turn-last,outside_entry_return=wall-returned)
            else:
                r=doc["rows"][i]
                mode=j["arm"]
                require(r["index"]==i and r["case"]==j["name"] and r["audit"] is audit
                        and r["arm"]==mode==route["arm"] and route["reused"]==0
                        and (route["kg"],route["vg"])==(32,64) and not r["failures"]
                        and route["projections"]==(3120 if mode=="native" else 0)
                        and r["matched_anchor"] and r["matched_through_stop"] and
                        not r["foreign_marker"] and r["visible"],"Fast-02 join")
                s=dict(r,exact=r["strict"],predictions_sha256=r["ids_sha256"])
        stop=next((k for k,v in enumerate(ids) if v in STOPS),64)
        require(sha(enc(ids))==s["predictions_sha256"] and stop==s["visible_ids"] and
                s["stop_id"]==(ids[stop] if stop<64 else None) and type(s["exact"]) is bool,
                "prediction or stop drift")
        width=46080 if kv=="G64" else 48640
        require(j["allocated"]==width*(9728 if n==8192 else 33792),"pitch")
        fields=s["fields"]
        require(all(type(v) is bool for v in fields.values()) and
                (not s["exact"] or all(fields.values())),"score")
        memory=dict(sampled_peak=sampled,footprint=x["phys_footprint_peak_bytes"],
                    resident=x["resident_bytes"],kv_allocated=j["allocated"])
        require(all(number(v) and v<LIMIT for v in memory.values()),"memory")
        rows.append(dict(session=pin,index=i,n=n,document=j["name"],prompt=prompt,kv=kv,
                         mode=mode,block=j.get("block",1),policy="forced",
                         audit="detached" if audit else "none",
                         status="ok",power=t["power_start"],clocks_ns=clocks,memory=memory,
                         samples=len(t["samples"]),misses=len(t["missed"]),exact=s["exact"],
                         stop_ordinal=stop+1 if stop<64 else None,fields=fields,
                         predictions=sha(enc(ids)),prefix=sha(enc(ids[:stop+1])),
                         prefill=active["prefill"]["sha256"] if active else None,
                         final=active["final"]["sha256"] if active else None))
    return rows


def correct(row):
    return row["audit"]!="detached" and row["status"]=="ok" and row["exact"] is True and row["stop_ordinal"] is not None


def cost_window(row):
    """Forced = internal logical stop from process launch. Natural = host stop receipt."""
    if not correct(row):
        return None
    c=row["clocks_ns"]
    if row["policy"]=="natural":
        return [c["launch_to_stop"]]*2
    # Require only that the internal stop is no earlier than first ID,
    # and that the process covers the callback. No tps interpolation.
    return [c["engine_first_id"]+c.get("entry_to_turn",0),c["process"]]


def totals(rows):
    """Retain failures, deferred slots and every known cost. No incomplete totals."""
    good=[r for r in rows if correct(r)]
    intervals=[cost_window(r) for r in good]
    clocks={}
    for name in sorted(set().union(*(r["clocks_ns"] for r in rows))):
        times=[r["clocks_ns"][name] for r in rows if name in r["clocks_ns"]]
        clocks[name]=dict(known=len(times),observed_ns=sum(times),
                          total_ns=sum(times) if len(times)==len(rows) else None)
    states=Counter()
    for r in rows:
        outcome="audit" if r["audit"]=="detached" else r["status"]
        if outcome=="ok":
            outcome=("cap" if r["stop_ordinal"] is None else
                     "correct_stop" if correct(r) else "wrong_stop")
        states[outcome]+=1
    # Order-statistic intervals over all slots. Failed responses never arrive.
    frontier=[[l,h] for l,h in zip(sorted(x[0] for x in intervals),sorted(x[1] for x in intervals))]
    scored=[r for r in rows if r["status"]=="ok" and r["audit"]!="detached"]
    return dict(requests=len(rows),outcomes=dict(states),correct_stops=len(good),
                scored=len(scored),fields=[sum(sum(r["fields"].values()) for r in scored),
                                          sum(len(r["fields"]) for r in scored)],
                coverage_windows_ns=frontier+[None]*(len(rows)-len(good)),
                peak_sampled_bytes=max((r["memory"].get("sampled_peak") or 0 for r in rows),default=0) or None,
                known_samples=sum(r.get("samples") or 0 for r in rows),
                known_misses=sum(r.get("misses") or 0 for r in rows),clocks=clocks)


def paired(rows, slots):
    """Each pair is an ordered (control, alternative) tuple of registered slots."""
    index={r["index"]:r for r in rows}
    require(rows and slots and len(index)==len(rows) and
            len({r["session"] for r in rows})==len({r["policy"] for r in rows})==
            len({r["n"] for r in rows})==1 and
            len(set(i for p in slots for i in p))==len(rows)==len(slots)*2,"panel identity")
    require(digest(rows[0]["session"]) and rows[0]["policy"] in ("natural","forced")
            and rows[0]["n"] in (8192,32704),"session or clock profile")
    for r in rows:
        if r["status"]=="ok":
            c=r["clocks_ns"]
            require(number(r["samples"]) and r["samples"]>=2 and r["misses"] in (0,1)
                    and number(r["memory"].get("sampled_peak")) and
                    all(number(v) and v<LIMIT for v in r["memory"].values()),"pressure")
            require(number(c.get("engine_first_id")) and number(c.get("process"))
                    and c["engine_first_id"]<c["process"],"missing clocks")
            if r["policy"]=="natural":
                require(number(c.get("launch_to_stop")) and number(c.get("launch_to_visible"))
                        and c["launch_to_visible"]<=c["launch_to_stop"]<=c["process"]
                        and r["audit"]=="inline" and digest(r["final"]),"natural clock or state")
            else:
                require(number(c.get("engine_first_text")) and number(c.get("engine_to_id64"))
                        and c["engine_first_id"]<=c["engine_first_text"]<=c["engine_to_id64"]
                        and c["engine_to_id64"]+c.get("entry_to_turn",0)<=c["process"]
                        and r["audit"]=="none","missing forced evidence")
    left,right,comparisons=[],[],[]
    for a,b in slots:
        require(a in index and b in index,"missing slot")
        l,r=index[a],index[b]
        require(l["power"]==r["power"]=="AC Power" and l["audit"]==r["audit"]!="detached"
                and (l["prompt"],l["block"],l["document"])==(r["prompt"],r["block"],r["document"]),
                "unmatched pair")
        same_width=l["kv"]==r["kv"]
        require(same_width != (l["mode"]==r["mode"]),"change only one factor")
        verified=l["status"]==r["status"]=="ok"
        if verified and same_width:
            require(l["predictions"]==r["predictions"] and l["fields"]==r["fields"]
                    and l["exact"] is r["exact"] and l["stop_ordinal"]==r["stop_ordinal"]
                    and (l["prefill"],l["final"])==(r["prefill"],r["final"]),
                    "route identity")
        left.append(l)
        right.append(r)
        strict=correct(l) and correct(r)
        delta=lambda key: l["clocks_ns"][key]-r["clocks_ns"][key] if verified else None
        proof=None
        if strict:
            lo,hi=cost_window(l)
            lower,upper=cost_window(r)
            proof=[lo-upper,hi-lower]
        comparisons.append(dict(slots=[a,b],control_first=a<b,
            strict_status="both" if strict else "unverified" if not verified else
            "control_only" if correct(l) else "alternative_only" if correct(r) else "neither",
            first_id_difference_ns=delta("engine_first_id"),process_difference_ns=delta("process"),
            same_through_stop=l["prefix"]==r["prefix"] if verified else None,
            correct_difference_ns=proof,
            exit_before_other_first_id_ns=(l["clocks_ns"]["engine_first_id"]-r["clocks_ns"]["process"]
                                           if strict else None)))
    label=lambda rr:{(r["kv"],r["mode"]) for r in rr}
    require(len(label(left))==len(label(right))==1,"arm mixture")
    orders=Counter((r["prompt"],r["index"]<q["index"]) for r,q in zip(left,right))
    reversed_per_doc=all(orders[p,not side]==count for (p,side),count in orders.items())
    strict_all=all(x["strict_status"]=="both" for x in comparisons)
    return dict(control="/".join(next(iter(label(left)))),alternative="/".join(next(iter(label(right)))),
                first_control=sum(x["control_first"] for x in comparisons),reversed_per_doc=reversed_per_doc,
                strict_all=strict_all,control_cost=totals(left),alternative_cost=totals(right),
                pairs=comparisons,ranking_eligible=False)


def public(bank=BANK):
    bundles={k:publication(Path(bank)/k,v) for k,v in PINS.items()}
    width,short,fast=(forced(k,bundles[k]) for k in PINS)
    controls={r["prompt"]:r for r in width if r["n"]==32704 and r["kv"]=="K32"}
    for r in fast:
        base=controls[r["prompt"]]
        require(base["predictions"]==r["predictions"] and base["fields"]==r["fields"]
                and base["exact"]==r["exact"],"Fast-02 prior")
    for r in short:
        base=width[0 if r["kv"]=="G64" else 1]
        require(base["prompt"]==r["prompt"] and base["predictions"]==r["predictions"],"short prior")
    for arm,split,key in ((short,4,"kv"),(fast,8,"prompt")):
        proofs={}
        for r in arm[:split]:
            roots=r["prefill"],r["final"]
            require(r["audit"]=="detached" and all(map(digest,roots)) and roots==proofs.setdefault(r[key],roots),
                    "detached state")
        require(len(proofs)==split//2 and all(r["audit"]=="none" for r in arm[split:]),"audit inventory")
    panels={}
    def compare(name,rows,field,a,b):
        subset=[r for r in rows if r[field] in (a,b)]
        ids=lambda v:[r["index"] for r in subset if r[field]==v]
        panels[name]=paired(subset,list(zip(ids(a),ids(b),strict=True)))
    for n in (8192,32704):
        compare(f"width_{n}",[r for r in width if r["n"]==n],"kv","G64","K32")
    for keys in ("AC","BD","AB","CD"):
        subset=[r for r,j in zip(short,bundles["control8k-01"][2]["plan.json"]["jobs"])
                if r["audit"]=="none" and j["cell"] in keys]
        field="kv" if keys in ("AC","BD") else "mode"
        compare("short_"+keys,subset,field,*(("G64","K32") if field=="kv" else ("reference","packed")))
    compare("native_32704",fast[8:],"mode","reference","native")
    return dict(claim=False,fallback_count=None,indices=PINS,panels=panels,records=dict(zip(PINS,(width,short,fast))),
                audits={"control8k-01":totals(short[:4]),"fast-k32-02":totals(fast[:8])})


def natural_row(r,j,anchor,event):
    """Check a verified K32 observation against its own wire and its distinct Fast-02 parent."""
    state,wire,monitor=event["state"],event["clock"],event["monitor"]
    count=anchor["stop_ordinal"]
    require(r["verified"] is True and r["status"]==wire["status"]=="ok"
            and wire["index"]==j["index"] and wire["arm"]==j["arm"]
            and wire["prompt_sha256"]==j["prompt_sha256"] and wire["binary"]==j["binary"]
            and wire["policy"]=="natural" and wire["n"]==32704
            and r["execution_ok"] is r["reaped"] is monitor["reaped"] is True
            and r["guard"] is monitor["fault"] is event["failure"] is None
            and monitor["post"]=="ok" and r["issues"]==[]
            and r["outer_returncode"]==r["returncode"]==wire["returncode"]==0,"process guard")
    require(r["tokens_sha256"]==j["tokens_sha256"]==anchor["prefix"]==state["tokens_sha256"]==wire["tokens_sha256"]
            ==sha(enc([e[0] for e in wire["events"]])) and r["received"]==r["matched_ids"]==
            len(wire["events"])==state["count"]==count and r["stop_id"]==wire["events"][-1][0] in STOPS
            and all(e[0] not in STOPS for e in wire["events"][:-1])
            and r["fields"]==anchor["fields"] and r["exact"] is anchor["exact"] is r["credited"]
            and r["outcome"]==("correct_stop" if r["exact"] else "wrong_stop"),"natural IDs or score")
    proof=state["proof"]
    kv=proof["active_kv"]
    require(proof["arm"]==j["arm"] and proof["reused"]==0 and
            proof["prompt_sha256"]==j["prompt_sha256"] and
            r["prompt_after_sha256"]==j["prefix_anchor"]==anchor["prefill"]==kv["prompt_after"]["sha256"]
            and r["active_rows"]==wire["cache_rows"]==32703+count and
            r["active_bytes"]==r["active_rows"]*48640 and r["allocated_bytes"]==33792*48640
            and digest(r["active_sha256"]) and r["active_sha256"]==kv["final"]["sha256"]
            and r["active_sha256"]!=anchor["prefill"],"active proof")
    memory={k:r[k] for k in ("resident","footprint","peak_rss")}
    memory.update(sampled_peak=r["peak_bytes"],kv_allocated=r["allocated_bytes"])
    require(all(number(v) and v<LIMIT for v in memory.values()) and r["samples"]>=2 and
            r["max_gap_ns"]<=1_500_000_000 and r["missed"] in (0,1),"pressure")
    ready,go,first,text,stop,wire_end,elapsed=(r[k] for k in (
        "launch_to_ready_ns","go_ns","launch_to_id_ns","launch_to_visible_ns",
        "launch_to_stop_ns","launch_to_wire_drain_ns","elapsed_ns"))
    require([ready,go,first,text,stop,wire_end,elapsed]==[wire["ready_ns"],wire["go_ns"],
            wire["events"][0][2],wire["visible_ns"],wire["events"][-1][2],
            wire["host_drain_ns"],wire["elapsed_ns"]] and
            all(map(number,(ready,go,first,text,stop,wire_end,elapsed))) and
            ready<=go<first<=text<=stop<=wire_end<=elapsed and
            r["launch_to_credited_stop_ns"]==(stop if r["exact"] else None)
            and r["prepared_to_credited_stop_ns"]==(stop-go if r["exact"] else None)
            and r["prepared_to_stop_ns"]==stop-go,"delivery")
    previous,callback=go,0
    for token,clock,received,rendered in wire["events"]:
        require(callback<clock<=received-go and previous<=received<=wire_end and
                (rendered is None if token in STOPS else received<=rendered<=wire_end),"callback order")
        previous,callback=rendered or received,clock
    engine,final,drain,back,audit=(r[k] for k in ("engine_ttft_ns","engine_stop_ns",
                                                 "engine_drained_ns","engine_return_ns","audit_ns"))
    require([engine,final,drain,back,audit]==[state["first_ns"],state["last_ns"],
            state["drained_ns"],state["returned_ns"],state["audit_end_ns"]-state["audit_start_ns"]]
            and engine==wire["events"][0][1] and final==callback and back==wire["engine_drain_ns"]
            and 0<engine<=first-go and engine<=final<=stop-go and final<=drain<=back<=wire_end-go
            and back<=state["audit_start_ns"] and audit>0 and
            max(go,state["turn_ns"])+state["audit_end_ns"]<=r["launch_to_exit_seen_ns"]<=elapsed
            and 0<state["setup_ns"]<=state["ready_ns"]<=state["turn_ns"]
            and r["supervision_ns"]==r["before_ns"]+r["collect_ns"]+r["after_ns"]
            and r["collect_ns"]>=elapsed,"engine clock")
    clocks=dict(engine_first_id=engine,engine_stop=final,engine_generation=final-engine,
                engine_drain_tail=drain-final,engine_return=back,session_init=state["ready_ns"]-state["setup_ns"],
                launch_to_ready=ready,go=go,launch_to_first_id=first,launch_to_visible=text,
                launch_to_stop=stop,prepared_to_stop=stop-go,host_first_id_to_stop=stop-first,
                wire_drain_after_stop=wire_end-stop,launch_to_exit_seen=r["launch_to_exit_seen_ns"],
                audit=audit,process=elapsed,stop_to_observer=elapsed-stop,supervision=r["supervision_ns"])
    return dict(status="ok",exact=r["exact"],stop_ordinal=count,fields=r["fields"],
                samples=r["samples"],misses=r["missed"],clocks_ns=clocks,memory=memory,
                predictions=r["tokens_sha256"],prefix=r["tokens_sha256"],
                prefill=anchor["prefill"],final=r["active_sha256"])


def completion(package, fast):
    """Add only an independently authenticated K32Completion publication. No cross-panel clocks."""
    meta,files,rec,doc=package
    plan=rec["plan.json"]
    pin=meta["pin"]
    require(doc["pin"]==pin and doc["evidence"]==meta["evidence"] and
            plan["study"]=="fast-k32-natural-v1" and plan["sources"]["study"]==
            "efaab5d2b84e4480ff297b696632085bbfcaabfae810443ca17c38d2bdebd164"
            and plan["build"]["stage"]=="115813e4eefd4829a073c30db34febe17c40433e6b9897d27188c29d5ff04f7e"
            and doc["fast_pin"]==plan["parent"]["fast"]==fast[0]["session"]
            and doc["fast_evidence"]==plan["parent"]["evidence"]==
            "5c61ea22c699bd512864cc1eb6cefb036294e05fe4b22f205fe4b9a249bc0cad"
            and plan["reuse"]==plan["swapouts"]==0 and plan["power"]=="AC Power"
            and plan["peak_exclusive"]==LIMIT and plan["limit"]==64 and plan["row_bytes"]==48640
            and plan["host"]==HOST and plan["checkpoint"]==CHECKPOINT and
            doc["release"] is doc["adaptive_authority"] is doc["ranking_eligible"] is
            doc["timing_eligible"] is False,"completion registration")
    count=doc["verified"]
    require(len(plan["jobs"])==len(doc["rows"])==16 and type(count) is int and 0<=count<=16
            and doc["complete"] is (count==16) and meta["stopped"] is (count<16)
            and (doc["failure"] is None if count==16 else doc["failure"]["index"]==count),
            "incomplete denominator")
    records=[]
    previous=pin
    roots={}
    for i,(j,r,anchor) in enumerate(zip(plan["jobs"],doc["rows"],fast,strict=True)):
        index=f"{i:02}"
        require(j["index"]==r["index"]==i and j["repeat"]==r["repeat"]==1+i//8 and
                j["arm"]==r["arm"]==j["route"]==anchor["mode"] and j["n"]==r["n"]==32704
                and j["binary"]==plan["build"]["binary"] and j["document"]==r["document"]==anchor["document"]
                and j["prompt_sha256"]==anchor["prompt"] and r["verified"] is (i<count),"natural slot")
        base=dict(index=i,n=32704,document=r["document"],prompt=anchor["prompt"],session=pin,
                  block=r["repeat"],power=plan["power"],mode=r["arm"],kv="K32",
                  policy="natural",audit="inline")
        if i<count:
            marker=dict(pin=pin,previous=previous,index=i,archive=j["archive"])
            item=rec[index+".json"]
            event=item["event"]
            require(marker==rec[index+".started"]==item["marker"]==event["ticket"] and
                    rec[index+".outer"]==dict(marker=marker,started=files[index+".started"],
                          receipt=files[index+".json"],returncode=0),"supervisor chain")
            previous=files[index+".outer"]
            row=natural_row(r,j,fast[i%8],event)
            require(roots.setdefault(base["prompt"],row["final"])==row["final"],"state drift")
        else:
            require(r["credited"] is False and (r["status"]=="deferred") is (i>count)
                    and (i>count or r["issues"]),"interruption")
            # Preserve known costs of an unsuccessful attempt. Never impute zero for an unobserved cost.
            clocks={k:r[f] for f,k in (("elapsed_ns","process"),("supervision_ns","supervision"))
                    if r.get(f) is not None}
            observed={k:r[k] for k in ("engine_ttft_ns","launch_to_id_ns","launch_to_visible_ns",
                "launch_to_stop_ns","engine_drained_ns","audit_ns","launch_to_exit_seen_ns")
                if r.get(k) is not None}
            row=dict(status="failed" if i==count else "deferred",issues=r["issues"],
                     reported_status=r["status"],clocks_ns=clocks,fields={},
                     unverified_clocks_ns=observed,outer_returncode=r.get("outer_returncode"),
                     samples=r.get("samples"),misses=r.get("missed"),
                     memory=dict(sampled_peak=r.get("peak_bytes"),peak_rss=r.get("peak_rss")),
                     stop_ordinal=None,exact=False)
        records.append(dict(**base,**row))
    require(doc["correct_stops"]==sum(map(correct,records)),"completion credit")
    def slots(role):
        return [r["index"] for r in records if r["mode"]==role]
    return dict(complete=doc["complete"],failure=doc["failure"],records=records,
                panel=paired(records,list(zip(slots("reference"),slots("native"),strict=True))))


def compact(summary):
    """Small public decision record. The default output retains every row and cost."""
    result={"claim":False,"panels":{}}
    panels=dict(summary["panels"])
    if "additional" in summary:
        panels["natural_32704"]=summary["additional"]["panel"]
        result["natural_failure"]=summary["additional"]["failure"]
    for name,p in panels.items():
        pairs=p["pairs"]
        info=dict(order_reversed_per_document=p["reversed_per_doc"],
                  outcomes=dict(Counter(x["strict_status"] for x in pairs)),
                  control_first=p["first_control"],
                  strict_exit_before_other_first_id_ns=[x["exit_before_other_first_id_ns"] for x in pairs],
                  eligible=False)
        for arm in ("control","alternative"):
            costs=p[arm+"_cost"]
            n=costs["requests"]
            means={key:round(v["total_ns"]/(n*NS),6) if v["total_ns"] is not None else None
                   for key,v in costs["clocks"].items()}
            info[p[arm]]=dict(n=n,outcomes=costs["outcomes"],fields=costs["fields"],
                              half_covered_ns=costs["coverage_windows_ns"][(n-1)//2],
                              full_covered_ns=costs["coverage_windows_ns"][-1],
                              process_peak_sample_bytes=costs["peak_sampled_bytes"],
                              observed_process_ns=costs["clocks"].get("process",{}).get("observed_ns"),
                              all_slot_mean_s=means)
        result["panels"][name]=info
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completion",nargs=2,metavar=("PUBLICATION","INDEX_SHA256"))
    parser.add_argument("--bank",type=Path,default=BANK)
    parser.add_argument("--summary",action="store_true")
    args=parser.parse_args()
    summary=public(args.bank)
    if args.completion:
        summary["additional"]=completion(publication(*args.completion),summary["records"]["fast-k32-02"])
        summary["additional"]["index_sha256"]=args.completion[1]
    print(json.dumps(compact(summary) if args.summary else summary,sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
