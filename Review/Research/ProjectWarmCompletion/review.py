"""Score already replayed warm requests through the callback of the natural stop."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import runpy

HERE=Path(__file__).resolve().parent
MANIFEST=HERE.parents[1]/"docs/prefill/project-verification/manifest.json"
STAMPS=("87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7",
        "027dd360c4be8e954ecebfa3a5d90ffc4c581b34d945524eab870a10314c79a4")
CLOCK=HERE.parent/"ProjectWarmReview/review.py"
SLOTS=("agent_a","agent_b","chat")
STOPS=(151643,151645)
LIMIT=12<<30
CAP=2560<<20


def check(ok,why):
    if not ok:
        raise ValueError(why)


def pinned(path,stamp):
    raw=path.read_bytes()
    check(not path.is_symlink() and sha256(raw).hexdigest()==stamp,"changed reference")
    return raw


CASES={(q["size"],q["name"]):q for q in json.loads(pinned(MANIFEST,STAMPS[0]))["cases"]
       if q["name"] in ("agent_a","agent_b","chat_short")}
pinned(CLOCK,STAMPS[1])
W=runpy.run_path(str(CLOCK))


def answer(ids,target):
    # Admit the complete observed grammar only. Other tokenizers need their own review.
    check(type(ids) is list and 0<len(ids)<=64 and all(type(i) is int for i in ids),"bad IDs")
    stop=ids[-1] in STOPS
    check(stop or len(ids)==64,"early termination without stop")
    text=ids[:-1] if stop else ids
    check(all(i==220 or 15<=i<=24 for i in text),"unknown response grammar or internal stop")
    words="".join(" " if i==220 else str(i-15) for i in text).split()
    exact=words==target
    return dict(exact=exact,stopped=stop,status=("correct" if exact else "incorrect") if stop else "truncated")


def terminal(job,case,control,original,start,finish):
    check(job["status"]=="served" and job["limit"]==64 and job["admission"]["limit"]==CAP and
          job["admission"]["accepted"]==1,"wrong treatment")
    check(set(control)=={"ids","active_tokens","prompt_sha256","cache_sha256"} and
          job["prompt_sha256"]==case["sha256"] and
          all(job[k]==v for k,v in control.items()),"fresh control mismatch")
    ids,decisions,delivery=job["ids"],job["token_times_ns"],job["callback_times_ns"]
    result=answer(ids,case["expected"])
    check(job["active_tokens"]==case["length"]+len(ids)-1 and
          all(result[k] is original[k] for k in ("exact","stopped")) and
          not original["foreign_anywhere"] and original["visible"] is True,"score mismatch")
    check(len(ids)==len(decisions)==len(delivery) and
          all(type(t) is int for t in [*decisions,*delivery]) and
          decisions==sorted(decisions) and delivery==sorted(delivery) and
          all(a<=b for a,b in zip(decisions,delivery,strict=True)) and
          job["first_ns"]==decisions[0] and job["first_callback_ns"]==delivery[0] and
          job["last_ns"]==decisions[-1],"bad token clocks")
    sequence=[start,job["enqueued_ns"],job["received_ns"],job["begin_ns"],decisions[0],
              delivery[0],job["visible_ns"],delivery[-1],job["end_ns"],job["return_ns"],finish]
    check(all(type(t) is int and t>0 for t in sequence) and sequence==sorted(sequence),"unbounded completion")
    return dict(status=result["status"],callback=delivery[-1] if result["status"]=="correct" else None,
                last_prediction=decisions[-1],stop_gap_ns=delivery[-1]-decisions[-1] if result["stopped"] else None)


def measure(plan,run,i,trial):
    events=trial["events"]
    check(len(events)==1 and trial["index"]==i and trial["arm"]==run["arm"] and
          trial["swap_before"]==trial["swap_after"] and run["swapouts"]==0 and
          abs(trial["elapsed_ns"]-run["elapsed_s"]*1e9)<1 and
          0<run["service_ns"]<trial["elapsed_ns"],"changed trial or budget")
    event=events[0]
    view=W["clocks"](event,run,i,plan)
    start,finish=event["clock_ns"],event["end_ns"]
    origin=event["submit_ns"]-view["ns"]["submission"]
    items={}
    for j,slot in enumerate(SLOTS):
        if slot not in view["work"]:
            check(run["mode"]=="alone" and slot!="chat" and event.get(slot) is None,"missing work")
            continue
        name="chat_short" if slot=="chat" else slot
        job=event[slot]
        row=terminal(job,CASES[plan["n"],name],plan["controls"][j],plan["scores"][name],start,finish)
        stop=row["callback"]
        submitted=job["enqueued_ns"]
        requested=origin if slot=="chat" else submitted
        items[slot]=dict(status=row["status"],scheduled_ns=stop-requested if stop else None,
                         submitted_ns=stop-submitted if stop else None,stop_gap_ns=row["stop_gap_ns"])
    return dict(mode=run["mode"],depth=run["arm"],items=items,
                service_ns=finish-start,process_ns=trial["elapsed_ns"])


def resource_hold(summary,runs,records):
    """Separate measured resource failures from missing or inconsistent evidence."""
    high,missed=[],[]
    peak=polls=0
    for i,(run,trial) in enumerate(zip(runs,records,strict=True)):
        trace=trial["trace"]
        # The primary replay has already checked every counter and poll timestamp.
        samples,misses=trace["samples"],trace["missed"]
        value=trace["sampled_peak_bytes"]
        check(type(value) is int and value>0 and value==run["sampled_peak_bytes"] and
              run["sampled_below_12_gib"] is (value<LIMIT) and
              len(samples)==run["samples"]>0 and len(misses)==run["missed_polls"] and
              len(samples)+len(misses)==trace["attempted"] and trace["swapouts"]==0,
              "resource receipt mismatch")
        peak=max(peak,value)
        polls+=len(misses)
        if value>=LIMIT:
            high.append(i)
        if misses:
            missed.append(i)
    check(summary["peak_gib"]==peak/2**30 and summary["missed_polls"]==polls and
          summary["swapouts"]==0,"resource summary mismatch")
    if not high and not missed:
        return None
    check(summary["eligible"] is False and (summary["profile"]=="screen" or
          (summary["observations_complete"] is False and summary["target_met"] is False)),
          "resource failure credited")
    return dict(over_limit_indices=high,missed_poll_indices=missed,missed_polls=polls,
                sampled_peak_bytes=peak)


def statistics(values,resources_ok=True):
    valid=[v for v in values if v is not None]
    return dict(observed=len(valid),mean_ms=mean(valid)/1e6 if resources_ok and valid else None,
                p95_ms=W["rank95"](valid)/1e6 if resources_ok and len(valid)==len(values)==100 else None)


def group(rows,resources_ok=True):
    totals=Counter()
    roles={}
    for slot in rows[0]["items"]:
        items=[row["items"][slot] for row in rows]
        counts=Counter(a["status"] for a in items)
        totals.update(counts)
        roles[slot]=dict(attempts=len(items),correct=counts["correct"],incorrect=counts["incorrect"],
                         truncated=counts["truncated"],
                         scheduled=statistics([a["scheduled_ns"] for a in items],resources_ok),
                         submitted=statistics([a["submitted_ns"] for a in items],resources_ok))
    correct=totals["correct"]
    service=sum(x["service_ns"] for x in rows)
    process=sum(x["process_ns"] for x in rows)
    return dict(launches=len(rows),attempts=totals.total(),correct=correct,incorrect=totals["incorrect"],
                truncated=totals["truncated"],all_correct=sum(
                    all(job["status"]=="correct" for job in row["items"].values()) for row in rows),
                service_seconds=service/1e9,process_seconds=process/1e9,
                service_per_minute=correct*60e9/service if resources_ok else None,
                process_per_minute=correct*60e9/process if resources_ok else None,roles=roles)


def review(plan,report,records):
    """Call after replay. The main eligibility and first-visible gates stay untouched."""
    summary=report["summary"]
    profile=plan["profile"]
    screen=profile=="screen"
    runs=report["runs"]
    check(plan["n"] in (8192,32704) and plan["study"]=="warm" and list(STOPS)==plan["stops"] and
          plan["memory_limit_exclusive"]==LIMIT and plan["cap_bytes"]==CAP and plan["max_predictions"]==64 and
          profile in ("screen","generation","prompt") and plan["scores"]==report["scores"] and
          summary["complete"] is True and summary["profile"]==profile and plan["n"]==summary["n"] and
          len(runs)==len(records)==len(plan["commands"])==len(plan["arms"])==(16 if screen else 200),
          "incomplete warm plan")
    groups=defaultdict(list)
    for i,(trial,row) in enumerate(zip(records,runs,strict=True)):
        check(trial["pin"]==report["pin"],"changed plan identity")
        item=measure(plan,row,i,trial)
        groups[(item["mode"],item["depth"])].append(item)
    if screen:
        check({k:len(v) for k,v in groups.items()}=={
            (mode,depth):count for depth in ("one","two")
            for mode,count in [("alone",2),("deadline",2),("decode",4)]},"screen groups")
    else:
        busy="decode" if profile=="generation" else "deadline"
        check(len(groups)==2 and {k[0] for k in groups}=={"alone",busy} and
              len({k[1] for k in groups})==1 and all(len(v)==100 for v in groups.values()),"tail groups")
        for a,b in zip(runs[::2],runs[1::2],strict=True):
            check({a["mode"],b["mode"]}=={"alone",busy},"unpaired arrival")
    hold=resource_hold(summary,runs,records)
    panels=[dict(mode=k[0],depth=k[1],**group(rows,hold is None)) for k,rows in sorted(groups.items())]
    return dict(pin=report["pin"],n=plan["n"],profile=profile,kv_bytes=CAP,
                process_limit_exclusive=LIMIT,resources_ok=hold is None,resource_hold=hold,
                panels=panels,release_qualified=False)
