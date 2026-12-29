"""Secondary accounting over a trusted v2 observer replay. No new answer scorer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
OBS = HERE.parent/"ProjectBackendObserver"
PINS = {
    "observer.py":"48986da7f6ae1d6f4add010c0af6ec9992f709dde0c2d832eb76371a715685d3",
    "replay.py":"42233fdc8122af86a30fca43533a6d0b0c929927387b2a974e4377e08651d36f",
}
for filename, expected in PINS.items():
    path = OBS/filename
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("observer drift")
R = runpy.run_path(str(OBS/"replay.py"))
require,same,valid = (R[k] for k in ("require","same","valid"))
NS,PEAK = 10**9,12<<30
LENGTHS = (8192,32704)
ARMS = ("original","llama","mlx")
POLICIES = ("forced","natural")
SLOTS = R["SLOTS"]
ORDER = [(i,p) for n in LENGTHS for p in POLICIES for i in sorted(SLOTS) if SLOTS[i]["n"]==n]
KEYS = ("sequence","index","n","arm","task","policy")
FIRST = ("engine_ttft_ns","prepared_to_id_ns","launch_to_id_ns",
         "prepared_to_visible_ns","launch_to_visible_ns")
END = ("engine_stop_ns","prepared_to_answer_ns","launch_to_answer_ns",
       "engine_last_id_ns","engine_drain_ns","launch_to_host_drain_ns")
positive = R["positive"]


def validate(row,j):
    i,policy=ORDER[j]
    slot=SLOTS[i]
    expected=dict(sequence=j,index=i,n=slot["n"],arm=slot["arm"],task=slot["task"],policy=policy)
    require(same({k:row[k] for k in KEYS},expected),"different schedule")
    status,attempt=row["status"],row["attempted"]
    require(type(attempt) is type(row["success"]) is bool,"attempt or answer")
    over=max(slot["resident_samples"])>=PEAK
    # A torn CPU-only exclusion can have a marker but no disposition.
    require(status=="interrupted" or (status=="over_budget") is over,"wrong budget policy")
    if not attempt or status=="interrupted":
        require((status=="interrupted") is attempt and status in ("unrun","over_budget","interrupted")
                and not row["success"] and not row.get("credit") and not row.get("execution_ok")
                and row.get("elapsed_ns") is None and not any(k in row for k in FIRST+END),
                "invented result or time")
        if over:
            require(row.get("archived_peak_bytes",max(slot["resident_samples"]))==max(slot["resident_samples"]),
                    "historical memory")
        return "failed" if attempt else status
    require(status in ("ok",*R["W"]["FAIL"]) and positive(row["elapsed_ns"]),"invalid execution")
    ok=status=="ok" and row["guard"] is None
    require(row["execution_ok"] is ok and row["credit"] is (ok and row["success"]),"credit drift")
    if status!="ok":
        require(not row["success"] and not any(k in row for k in FIRST+END),"failed output credited")
        return "failed"
    if ok:
        require(row["returncode"]==0 and row["reaped"] is True and row["samples"]>=2 and
                0<row["live_peak_bytes"]<=row["peak_bytes"]<PEAK and
                0<row["max_gap_ns"]<=R["GAP"] and 0<row["launch_to_exit_seen_ns"]<=row["elapsed_ns"] and
                row["missed"]+row["late_samples"]<=1,"unsafe completed observation")
    first,host,shown,end=(row[k] for k in ("engine_ttft_ns","launch_to_id_ns",
                                         "launch_to_visible_ns","launch_to_answer_ns"))
    last,stop,go=row["engine_last_id_ns"],row["engine_stop_ns"],row["go_ns"]
    # GO is sent before the engine starts its clock. The parent can drain a
    # buffered socket after child exit, so host receive time is a separate edge.
    if ok:
        require(row["launch_to_exit_seen_ns"]>=go+row["engine_drain_ns"],
                "child exited before engine drain")
    require(all(positive(row[k]) for k in (*FIRST[:3],"launch_to_ready_ns","go_ns",*END[1:]))
            and row["launch_to_ready_ns"]<=go<host<=end<=row["launch_to_host_drain_ns"]<=row["elapsed_ns"]
            and (shown is None or positive(shown) and host<=shown<=end)
            and first<=last<=row["engine_drain_ns"] and row["last_to_drain_ns"]==row["engine_drain_ns"]-last
            and row["host_drain_to_observer_end_ns"]==row["elapsed_ns"]-row["launch_to_host_drain_ns"],
            "delivery chronology")
    for event in ("id","visible","answer","correct"):
        duration=row["launch_to_"+event+"_ns"]
        require(row["prepared_to_"+event+"_ns"]==(None if duration is None else duration-go),
                "mixed parent clocks")
    n,cut=row["ids"],row["stop_index"]
    require(type(n) is int and 1<=n<=64 and (n==1)==(first==last) and
            n==(cut+1 if policy=="natural" and cut is not None else 64) and
            (stop is None if cut is None else type(cut) is int and 0<=cut<n and positive(stop)
             and first<=stop<=last and (cut==0)==(stop==first) and (cut==n-1)==(stop==last)),
            "stop or generation cap")
    count=len(slot["expected"])
    require(type(row["archived_ids_match"]) is bool,"archive comparison")
    if row["archived_ids_match"]:
        old=next((i for i,t in enumerate(slot["token_ids"]) if t in R["STOPS"]),None)
        require(cut==old and row["exact"] is slot["exact_answer"] and
                row["correct_positions"]==slot["correct_positions"],"changed score on the same archive IDs")
    require(type(row["exact"]) is bool and all(type(row[k]) is int and 0<=row[k]<=count
            and (not row["exact"] or row[k]==count) for k in ("correct_positions","positional")),
            "field accounting")
    credit=row["exact"] and cut is not None and shown is not None
    require(row["success"] is credit and row["launch_to_correct_ns"]==(end if credit else None),
            "wrong stop credit")
    if not ok:
        return "failed"
    if cut is None:
        return "capped_exact" if row["exact"] else "capped_wrong"
    return "correct" if credit else "wrong_stopped"


def aggregate(rows,keys):
    out={}
    for k in keys:
        observations=[r[k] for r in rows if r[k] is not None]
        out[k]=dict(observed=len(observations),observed_sum=sum(observations) if observations else None,
                    total=sum(observations) if len(observations)==4 else None,
                    median_observed=median(observations) if observations else None)
    return out


def card(rows,labels,budgets):
    attempted=[r for r in rows if r["attempted"]]
    measured=[r for r in attempted if r.get("execution_ok")]
    correct=[r for r in measured if r["credit"]]
    known=[r["elapsed_ns"] for r in attempted if "elapsed_ns" in r]
    statuses={r["task"]:labels[r["sequence"]] for r in rows}
    outcomes=list(statuses.values())
    complete=len(measured)==4
    accounted=sum(known) if len(known)==4 else None
    elapsed=sum(known) if known else None
    policy=rows[0]["policy"]
    total=aggregate(measured,FIRST+END)
    missed=[dict(task=r["task"],reason=r.get("guard") or r["status"],
                 archive_exclusion=max(SLOTS[r["index"]]["resident_samples"])>=PEAK,
                 elapsed_ns=r.get("elapsed_ns"),uncredited_correct=r["success"]) for r in attempted
            if not r.get("execution_ok")]
    visible={}
    for ns in budgets:
        visible[str(ns)]={}
        for origin in ("prepared","launch"):
            fast=[r for r in measured if (t:=r[origin+"_to_visible_ns"]) is not None and t<=ns]
            visible[str(ns)][origin]=dict(within=len(fast),within_and_correct=sum(r["credit"] for r in fast),
                                           correct_by_deadline=sum(r[origin+"_to_correct_ns"]<=ns for r in correct),
                                           valid=len(measured),scheduled=4)
    waits={r["task"]:dict(engine_stop_ns=r["engine_stop_ns"],prepared_ns=r["prepared_to_correct_ns"],
                           launch_ns=r["launch_to_correct_ns"]) for r in correct}
    distribution=aggregate(correct,("engine_stop_ns","prepared_to_correct_ns","launch_to_correct_ns"))
    forced=None
    if complete and policy=="forced":
        interval=sum(r["engine_last_id_ns"]-r["engine_ttft_ns"] for r in measured)
        forced=dict(decode_ids=252,engine_decode_ns=interval,decode_ids_per_second=252*NS/interval)
    return dict(scheduled=4,attempted=len(attempted),valid=len(measured),failed=len(missed),
                failures=missed,unrun=outcomes.count("unrun"),excluded=outcomes.count("over_budget"),
                task_disposition=statuses,complete=complete,stopped_correct=len(correct),
                archive_drift=[r["task"] for r in measured if not r["archived_ids_match"]],
                wrong_stopped=outcomes.count("wrong_stopped"),capped_wrong=outcomes.count("capped_wrong"),
                capped_exact=outcomes.count("capped_exact"),legacy=sum(r["correct_positions"] for r in measured),
                positional=sum(r["positional"] for r in measured),fields_scheduled=21,
                fields_observed=sum(len(SLOTS[r["index"]]["expected"]) for r in measured),
                observed_elapsed_ns=elapsed,unknown_attempt_costs=len(attempted)-len(known),
                all_attempts_elapsed_ns=accounted,valid_waits=total,correct_waits=waits,
                conditional_correct=distribution,visible_budgets_ns=visible,
                no_visible=sum(r["launch_to_visible_ns"] is None for r in measured),
                correct_per_observer_minute=len(correct)*60*NS/accounted if accounted else None,
                forced_work=forced,observed_peak_bytes=max((r["peak_bytes"] for r in attempted
                                                     if r.get("peak_bytes")),default=None),
                live_peak_bytes=max((r["live_peak_bytes"] for r in attempted
                                     if r.get("live_peak_bytes")),default=None),
                late_samples=sum(r.get("late_samples",0) for r in attempted),
                missed_polls=sum(r.get("missed",0) for r in attempted),
                archived_exclusions={r["task"]:max(SLOTS[r["index"]]["resident_samples"])
                                     for r in rows if max(SLOTS[r["index"]]["resident_samples"])>=PEAK})


def review(report,pin,evidence,*,visible_budgets_ns=()):
    """Use the trusted result of replay.py::replay. External pins identify the raw ledger."""
    budgets=sorted(visible_budgets_ns)
    require(all(positive(x) for x in budgets) and len(budgets)==len(set(budgets)),"invalid deadline")
    require(valid(pin) and valid(evidence) and (report["pin"],report["evidence"])==(pin,evidence)
            and report["energy_j"] is report["user_display_ns"] is None
            and report["release"] is report["eligible_for_claims"] is False,"receipt identity or scope")
    rows=report["rows"]
    require(len(rows)==len(ORDER)==48 and type(report["observed"]) is int and 0<=report["observed"]<=48,
            "incomplete schedule")
    observed=report["observed"]
    labels=[validate(row,i) for i,row in enumerate(rows)]
    failed=[i for i,label in enumerate(labels) if label=="failed"]
    require((report["terminal"] is None or type(report["terminal"]) is int) and
            failed==([] if report["terminal"] is None else [report["terminal"]])
            and (not failed or failed==[observed-1]) and report["complete"] is (observed==48 and not failed)
            and all(r["attempted"] is (i<observed and labels[i]!="over_budget")
                    for i,r in enumerate(rows)),"attempt after failure or missing observation")
    by_slot={}
    for i in SLOTS:
        two=[r for r in rows if r["index"]==i]
        state=report["prefix"][str(i)]
        require(state in (("agree","drift") if all(r.get("execution_ok") for r in two) else
                ("over_budget",) if two[0]["status"]=="over_budget" else ("incomplete",)),"wrong prefix status")
        if state=="agree":
            require(all(two[0][k]==two[1][k] for k in ("exact","success","correct_positions",
                    "positional","stop_index")),"same prefix with a different score")
        if state=="drift":
            require(not all(r["archived_ids_match"] for r in two),"impossible prefix drift")
        by_slot[str(i)]=state
    groups,availability={},{}
    for n in LENGTHS:
        for policy in POLICIES:
            p=f"{n}/{policy}"
            ready=[]
            for arm in ARMS:
                k=p+"/"+arm
                block=[r for r in rows if (r["n"],r["policy"],r["arm"])==(n,policy,arm)]
                g=groups[k]=card(block,labels,budgets)
                old=report["groups"][k]
                require(all(g[key]==old[key] for key in ("scheduled","attempted","valid","failed","excluded",
                        "unrun","stopped_correct","wrong_stopped","capped_exact","legacy","positional",
                        "fields_scheduled")) and g["capped_wrong"]+g["capped_exact"]==old["capped"]
                        and g["observed_elapsed_ns"]==old["recorded_elapsed_ns"]
                        and g["valid_waits"]["engine_ttft_ns"]["total"]==old["ttft_total_ns"]
                        and g["valid_waits"]["launch_to_visible_ns"]["total"]==old["visible_total_ns"]
                        and g["valid_waits"]["launch_to_answer_ns"]["total"]==old["launch_to_answer_total_ns"]
                        and (g["forced_work"] or {}).get("engine_decode_ns")==old["decode_252_ids_ns"]
                        and [v["launch_ns"] for v in g["correct_waits"].values()]==old["conditional_correct_ns"],
                        "group disagreement")
                if g["complete"]:
                    ready.append(arm)
            availability[p]=dict(complete_configurations=ready,three_way=len(ready)==3,
                                 unmatched=[a for a in ARMS if a not in ready])
    return dict(pin=pin,evidence=evidence,complete=report["complete"],terminal=report["terminal"],
                observed_positions=observed,groups=groups,availability=availability,prefix=by_slot,
                units="ns",engine_clocks=R["W"]["CLOCKS"],peak_exclusive_bytes=PEAK,
                host_clock="time.monotonic_ns from launch or parent GO",
                scope="Whole configurations on four scheduled requests. Serial instrumented costs only.",
                energy_j=None,user_display_ns=None,sustained_capacity=None,eligible_for_claims=False,release=False)


def replay(root,pin,evidence,tokenizer,*,visible_budgets_ns=()):
    _,decode=R["tokenizer"](Path(tokenizer).resolve(strict=True))
    report=R["replay"](Path(root).resolve(strict=True),pin,evidence,decode)
    return review(report,pin,evidence,visible_budgets_ns=visible_budgets_ns)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    for k in ("pin","evidence","tokenizer"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--visible-ms",type=int,default=[],action="append")
    a=p.parse_args()
    try:
        data=replay(a.root,a.pin,a.evidence,a.tokenizer,visible_budgets_ns=[x*10**6 for x in a.visible_ms])
    except Exception as error:
        p.error("scorecard input rejected ("+type(error).__name__+")")
    print(json.dumps(data,separators=(",",":"),sort_keys=True,allow_nan=False))
