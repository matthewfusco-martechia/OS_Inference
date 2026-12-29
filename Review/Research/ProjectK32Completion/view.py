"""Independent score and latency checks for the four previously seen K32 requests."""
from html import escape
from pathlib import Path
import re
import runpy

K=runpy.run_path(str(Path(__file__).resolve().with_name("study.py")))
arms=("reference","native")
# Four seen requests in each of two orders per reader. Counts include the stop token.
cases={"agent_a":(28,4),"agent_b":(28,4),"archive_logbook":(49,7),"archive_dictionary":(56,8)}


def require(test):
    if not test:
        raise ValueError("K32 completion registration, state, score or clock drift")


def verified_view(doc,pin,stamp,stopped):
    enc=K["enc"]
    require(type(stopped) is bool and doc["complete"] is (not stopped)
            and doc["pin"]==pin and doc["evidence"]==stamp
            and doc["fast_pin"]==K["PIN"] and doc["fast_evidence"]==K["EVIDENCE"]
            and doc["release"] is doc["adaptive_authority"] is doc["ranking_eligible"]
            is doc["timing_eligible"] is False and doc["expected_ids"]==644
            and doc["archived_correct_through_stop_requests"]==12 and doc["scheduled_unique"]==4
            and (doc["failure"] is not None)==stopped)
    rows=doc["rows"]
    require(len(rows)==16 and len(doc["pairs"])==8 and set(doc["groups"])==set(arms))
    n=doc["verified"]
    require(type(n) is int and 0<=n<=16 and (doc["failure"]["index"]==n<16 if stopped else n==16))
    if stopped:
        failure=rows[n]
        require(type(failure["issues"]) is list and failure["issues"]
                and all(isinstance(s,str) and s for s in failure["issues"])
                and enc(doc["failure"])==enc(dict(index=n,issues=failure["issues"])))
    anchors=K["published"](K["BANK"]).anchors
    states={}
    credited=ids=0
    for i,r in enumerate(rows):
        name=list(cases)[i//2%4]
        ref_first=(i//2%2==i//8)
        side=int((i%2==0)!=ref_first)
        correct=name!="archive_logbook"
        require((r["index"],r["arm"],r["repeat"],r["document"],r["n"])==(i,arms[side],1+i//8,name,32704)
                and r["route"]==r["arm"] and r["archive"]==K["JOBS"][i]
                and r["verified"] is (i<n) and r["credited"] is (i<n and correct))
        for start in ("prepared","launch"):
            require(r[start+"_to_credited_stop_ns"]==(r[start+"_to_stop_ns"] if r["credited"] else None))
        if i>=n:
            require((r["status"]=="deferred")==(i>n))
            if i>n:
                expected=dict(index=i,archive=K["JOBS"][i],arm=arms[side],route=arms[side],n=32704,
                    repeat=i//8+1,document=name,outer_returncode=None,status="deferred",
                    verified=False,outcome="unknown",issues=[],credited=False,
                    launch_to_credited_stop_ns=None,prepared_to_credited_stop_ns=None)
                require(enc(r)==enc(expected))
            continue
        count,positions=cases[name]
        a=anchors[name]
        score=a["score"]
        require(r["outer_returncode"]==0 and r["issues"]==[] and r["exact"] is correct
                and r["status"]=="ok" and r["guard"] is None and r["execution_ok"] is True
                and r["reaped"] is True and r["returncode"]==0
                and r["stop_id"]==score["stop_id"] and r["tokens_sha256"]==score["through_stop_sha256"]
                and enc(r["fields"])==enc(score["fields"]) and r["prompt_after_sha256"]==a["prefix"]
                and isinstance(r["active_sha256"],str) and re.fullmatch("[0-9a-f]{64}",r["active_sha256"])
                and r["active_sha256"]!="0"*64 and r["active_sha256"]!=a["prefix"]
                and r["outcome"]==("correct_stop" if correct else "wrong_stop")
                and r["received"]==r["matched_ids"]==count and r["first_changed_index"] is None
                and r["active_rows"]==32703+count and r["active_bytes"]==r["active_rows"]*48640
                and r["allocated_bytes"]==33792*48640 and r["correct_positions"]==positions
                and sum(r["fields"].values())==positions and (correct or r["fields"]["Elm"] is False)
                and states.setdefault(name,r["active_sha256"])==r["active_sha256"])
        for event in ("visible","stop","wire_drain","exit_seen"):
            a=r["prepared_to_"+event+"_ns"]
            require(type(a) is int and a>0 and a+r["go_ns"]==r["launch_to_"+event+"_ns"])
        require(0<r["engine_ttft_ns"]<=r["engine_stop_ns"]<=r["engine_drained_ns"]<=r["engine_return_ns"]
                and 0<r["audit_ns"]<=r["prepared_to_exit_seen_ns"]-r["engine_return_ns"]
                and max(r["launch_to_wire_drain_ns"],r["launch_to_exit_seen_ns"])<=r["elapsed_ns"]
                and r["prepared_to_visible_ns"]<=r["prepared_to_stop_ns"]<=r["prepared_to_wire_drain_ns"])
        credited+=int(correct)
        ids+=count
    require(len(set(states.values()))==len(states))
    require(doc["matched_ids"]==ids and doc["correct_stops"]==credited
            and doc["matched_state_pairs"]==n//2 and doc["covered_questions"]==max(0,n-8)//2
            and doc["strict_unique"]==sum(all(r["credited"] for r in rows if r["document"]==k) for k in cases))
    keys=("prepared_to_visible_ns","launch_to_visible_ns","engine_stop_ns","engine_drained_ns",
          "prepared_to_wire_drain_ns","launch_to_wire_drain_ns","elapsed_ns",
          "prepared_to_credited_stop_ns","launch_to_credited_stop_ns")
    for i,pair in enumerate(doc["pairs"]):
        left,right=rows[2*i:2*i+2]
        buf={r["arm"]:r for r in (left,right)}
        valid=2*i+1<n
        strict=valid and left["credited"] and right["credited"]
        differences={k:buf["native"][k]-buf["reference"][k] if valid and
                     (strict or "credited" not in k) else None for k in keys}
        require(enc(pair)==enc(dict(document=left["document"],repeat=left["repeat"],first=left["arm"],
                    verified=valid,correct_stops=strict,native_minus_reference_ns=differences)))
    rebuilt=[dict(r,launch_to_correct_ns=r["launch_to_credited_stop_ns"],
                  prepared_to_correct_ns=r["prepared_to_credited_stop_ns"]) for r in rows]
    require(enc(K["summary"](rebuilt))==enc(doc["groups"]) and enc(rows)==enc(rebuilt))
    out={}
    for arm in arms:
        g=doc["groups"][arm]
        rr=[r for r in rows if r["arm"]==arm]
        good=[r for r in rr if r["verified"]]
        passed=[r for r in good if r["credited"]]
        require(g["verified"]==len(good) and g["correct_stops"]==len(passed)
                and g["scheduled"]==8 and g["deferred"]==sum(x["status"]=="deferred" for x in rr)
                and g["unverified_attempts"]==8-len(good)-g["deferred"])
        totals=g["complete_totals_ns"]
        for key in ("engine_ttft_ns","prepared_to_visible_ns","launch_to_visible_ns","launch_to_stop_ns",
                    "launch_to_wire_drain_ns","elapsed_ns"):
            require(totals[key]==(sum(r[key] for r in good) if len(good)==8 else None))
        for origin in ("launch","prepared"):
            require(g["credited_stops_ns"][origin]==[r[origin+"_to_stop_ns"] for r in passed])
        def mean(key):
            return None if stopped else totals[key]/8e9
        out[arm]=dict(verified=len(good),correct=len(passed),wrong=len(good)-len(passed),
                unverified=g["unverified_attempts"],deferred=g["deferred"],
                ttft_s=mean("engine_ttft_ns"),prepared_visible_s=mean("prepared_to_visible_ns"),
                launch_visible_s=mean("launch_to_visible_ns"),launch_drain_s=mean("launch_to_wire_drain_ns"),
                correct_stop_s=None if stopped else sum(r["launch_to_stop_ns"] for r in passed)/6e9)
    return dict(complete=not stopped,matched_ids=ids,correct_stops=credited,active_pairs=n//2,
                verified=n,by_arm=out,ranked=False)


def render(name,doc,table,link):
    counts=verified_view(doc,doc["pin"],doc["evidence"],not doc["complete"])
    rows=[]
    for arm,d in counts["by_arm"].items():
        def sec(key):
            return "—" if d[key] is None else f'{d[key]:.3f}'
        rows.append([arm.capitalize(),str(d["verified"]),str(d["correct"]),str(d["wrong"]),
            str(d["unverified"]),str(d["deferred"]),sec("ttft_s"),sec("prepared_visible_s"),
            sec("launch_visible_s"),sec("launch_drain_s"),sec("correct_stop_s")])
    note=("Each reader missed Elm twice. Only six correct completions per reader contribute to "
          "the correct-stop mean." if doc["complete"] else
          "Stopped before the full comparison. No timing means are credited.")
    if doc["failure"]:
        r=doc["rows"][doc["verified"]]
        location=escape(r["document"].replace("_"," ")+" · "+r["arm"])
        status=escape(r["status"].replace("_"," ")+" · "+r["outcome"].replace("_"," "))
        observed=escape(str(r.get("received","unknown")))
        first=r.get("first_changed_index")
        difference=" No changed ID established." if first is None else f' First changed ID at index {int(first)}.'
        issues=escape(", ".join(k.replace("_"," ") for k in r["issues"]))
        note+=f' Request {r["index"]+1} · {location} · {status}. IDs observed {observed}.{difference} Checks · {issues}.'
    return ('<h3>32K answers through their own stop tokens</h3>'+
        table(["K32 reader","Verified","Correct","Wrong","Unverified","Deferred","Engine first",
               "Prepared first visible","Launch to visible","Launch to drain","Launch to correct stop"],rows,
              "Seconds. Four seen questions, both orders. The engine, visible and drain columns include wrong stops.")+
        f'<p>{counts["matched_ids"]} of 644 scheduled IDs confirmed and {counts["active_pairs"]} of 8 '
        'active-state pairs matched. '+note+' The repeats test consistency. No release or ranking. '+
        link(name)+'</p>')
