"""Placement evidence from the complete matched public cohort. Never rescore a hypothetical wait."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import runpy

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"Review/Research/ProjectWarmQueueAudit/audit.py"
PIN="b13e8945e1215d7f3ad3f0dedc3cc1b9a9707d95641026c7aba598d23476e110"
if SOURCE.resolve()!=SOURCE or sha256(SOURCE.read_bytes()).hexdigest()!=PIN:
    raise ValueError("historical replay changed")
prior=runpy.run_path(str(SOURCE))
check,p95=prior["require"],prior["rank95"]
TAIL=prior["SCREEN"].parents[1]/"w-generation-32704-01/data"
WINDOW=50_000
BUDGET=2_000_000


def stats(values):
    check(len(values)==100 and all(type(v) is int and v>=0 for v in values),"incomplete panel")
    return dict(min_ns=min(values),mean_ns=mean(values),p95_ns=p95(values),max_ns=max(values))


def measured():
    panel,plan,report,items,vision=prior["replay"](prior["SCREEN"],TAIL)
    pairs,summary=panel["pairs"],report["summary"]
    check(len(items)==200 and len(pairs)==100 and
          {p[k]["index"] for p in pairs for k in ("idle","busy")}==set(range(200)) and
          all(sum(p["busy"]["value"]==v for p in pairs if p["order"]==order)==25
              for v in (8,16) for order in {p["order"] for p in pairs}),"pair inventory")
    waits={}
    for key in ("intended","submitted"):
        idle,busy=(stats([p[a]["ns"][key] for p in pairs]) for a in ("idle","busy"))
        target=idle["p95_ns"]*11//10
        waits[key]=dict(idle=idle,loaded=busy,cutoff_ns=target,
                        required_drop_ns=max(0,busy["p95_ns"]-target),
                        count_above=sum(p["busy"]["ns"][key]>target for p in pairs),
                        within=busy["p95_ns"]<=target)
    check(summary["target_met"] is (summary["observations_complete"] and
          not summary["missed_target_arrivals"] and all(w["within"] for w in waits.values())),
          "historical gate differs")
    samples=[]
    for p in pairs:
        x=items[p["busy"]["index"]]
        event,=x["events"]
        gate=prior["components"](event,x["marker"])
        job=event["agent_a"]
        k=event["value"]
        callback=job["callback_times_ns"][k-1]
        # Count all observed opportunities before interruption, including
        # the one full prediction between the trigger and detection.
        spans=[job["token_times_ns"][i+1]-job["callback_times_ns"][i] for i in range(k)]
        check(min(spans)>WINDOW and event["signal_ns"]>=callback and
              sum(gate.values())==p["busy"]["ns"]["queue"],"callback ordering")
        samples.append(dict(callback_to_submit=event["submit_ns"]-callback,
                            callback_to_receipt=event["received_ns"]-callback,
                            callback_to_reply=event["reply_ns"]-callback,
                            observed_intervals=sum(spans),nominal_windows=min(BUDGET,k*WINDOW),
                            **gate))
    # This amount of clock time covers neither a general request stream
    # nor measured scheduler performance. There is no candidate here.
    nominal=sum(s["nominal_windows"] for s in samples)
    span=sum(s["observed_intervals"] for s in samples)
    hist={arm:{k:stats([p[arm]["ns"][k] for p in pairs])
               for k in ("submission","queue","service")} for arm in ("idle","busy")}
    agents={role:dict(completion=stats([p["busy"]["work"][role]["to_return"] for p in pairs]),
                      exact=sum(p["busy"]["work"][role]["exact"] for p in pairs),
                      stopped=sum(p["busy"]["work"][role]["stop"] for p in pairs))
            for role in ("agent_a","agent_b")}
    return dict(schema=1,pins=prior["PINS"],profile=plan["profile"],measured_pairs=len(pairs),
                target_met=summary["target_met"],clocks=waits,parts=hist,
                detection_one_ordinal_late=len(samples),intervals={k:stats([s[k] for s in samples])
                for k in samples[0] if k not in ("nominal_windows","observed_intervals")},
                callback_aligned_reply_within_50us=sum(s["callback_to_reply"]<=WINDOW for s in samples),
                nominal_coverage=dict(window_ns=WINDOW,budget_ns=BUDGET,aggregate_intervals_ns=span,
                                      aggregate_windows_ns=nominal,percent=100*nominal/span),
                background=agents,correct_chats=[summary["exact_direct"],summary["exact_loaded_chat"]],
                exact_loaded_sets=panel["work"]["busy"]["all_jobs_exact_panels"],
                active_digests=summary["matched_active_states"],first_digits=vision["checked_jobs"],
                missed_arrivals=summary["missed_target_arrivals"],cancelled=vision["cancelled_jobs"],
                observations_excluded=0,candidate_measured=False,release=False)


if __name__=="__main__":
    print(json.dumps(measured(),sort_keys=True,indent=2,allow_nan=False))
