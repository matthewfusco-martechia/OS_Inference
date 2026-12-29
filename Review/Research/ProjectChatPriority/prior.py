"""Describe separate frozen controls. Do not combine them with a new screen."""
import json
from pathlib import Path
import runpy
from statistics import mean

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"study.py"))
R=S["OLD"]
SERVICE="9d2f2d919cc67ad32fd4db75e87a8acb82d7a49ce80400abb2ddfb6d80408fc6"


def service_floor(name):
    """Equal-weight generation observations. Every match is within arm and order block."""
    loaded,_=R["published"](name)
    idx=R["checked"](R["BANK"]/name/"index.json",R["PINS"][name])
    verified=R["checked"](R["BANK"]/name/"verified.json",idx["report_sha256"])["runs"]
    split=name=="y-screen-8192-01"
    R["require"](split or name=="w-screen-32704-01")
    group=4 if split else 8
    pairs={}
    for raw,proof in loaded:
        arm,i=raw["arm"],raw["index"]
        j,=[j for j,t in enumerate(verified) if t["mode"]=="alone" and t["arm"]==arm
            and i//group==j//group]
        idle=R["checked"](R["BANK"]/name/"data"/f"{j:02}.json",idx["files"][f"{j:02}.json"])
        R["require"](idle["index"]==j and idle["arm"]==arm and idle["pin"]==raw["pin"])
        pair={"decode":i,"alone":j,"ordinal":proof["value"]}
        for tag,r,v in (("busy",raw,proof),("idle",idle,verified[j])):
            event,=r["events"]
            wait=S["DELAYS"][event["value"]] if split and tag=="busy" else 0
            times=R["clocks"](event,wait)
            R["require"](times["submit_to_claim_ns"]==v["queue_ns"] and
                         times["claim_to_visible_ns"]==v["submit_ns"]-v["queue_ns"] and
                         times["due_to_visible_ns"]==v["intended_ns"]-wait and
                         event["chat"]["status"]=="served")
            pair[tag+"_private_ns"]=times["claim_to_visible_ns"]
            pair[tag+"_submit_ns"]=v["submit_ns"]
            pair[tag+"_sender_ns"]=times["due_to_submit_ns"]
        pairs.setdefault(arm,[]).append(pair)
    result={}
    for arm,items in pairs.items():
        R["require"](len(items)==4 and sorted(t["ordinal"] for t in items)==[8,8,16,16])
        total=lambda key:sum(t[key] for t in items)
        busy,idle=total("busy_private_ns"),total("idle_private_ns")
        due_floor=busy+total("busy_sender_ns")
        standard=total("idle_submit_ns")
        result[arm]=dict(pairs=items,busy_private_ms=busy/4e6,idle_private_ms=idle/4e6,
            private_ratio=busy/idle,private_over_110=10*busy>11*idle,
            no_busy_queue_due_ratio=due_floor/standard,
            no_busy_queue_due_over_110=10*due_floor>11*standard,
            due_slack_ms=(11*standard-10*due_floor)/40e6,
            private_pairs_over_110=sum(10*t["busy_private_ns"]>11*t["idle_private_ns"] for t in items))
    return result


def report():
    old=R["report"]()
    rows,_=R["published"]("y-screen-8192-01")
    controls=[]
    for row,proof in rows:
        if row["arm"]!="quarters":
            continue
        raw,=row["events"]
        k=raw["value"]
        due=raw["signal_ns"]+S["DELAYS"][k]
        job=R["yield_job"](row,proof)
        clocks=job["clocks"]
        entry,=[d for d in row["marker"]["decoders"] if d["slot"]==0]
        target,=[step for step in entry["veto"]["steps"] if step["ordinal"]==k and not step["resumed"]]
        # Static sensitivity only. Retain the switches and host clocks of
        # each old control. Do not impute new service or GPU times.
        cuts=[b for b in target["completed_blocks"] if b["commit_ns"]<=due<b["completed_ns"]]
        R["require"](len(cuts)==1)
        controls.append(dict(index=row["index"],signal=k,detected_ordinal=job["observed_ordinal"],
            scheduled_ns=S["DELAYS"][k],old_due_to_submit_ns=clocks["due_to_submit_ns"],
            observed_submit_to_drain_ns=clocks["submit_to_drain_ns"],
            observed_due_to_visible_ns=clocks["due_to_visible_ns"],
            after_final_hint_ns=clocks.get("receipt_after_final_check_ns"),
            fixed_trace_due_to_next_partial_end_ns=cuts[0]["completed_ns"]-due))
    R["require"]([r["index"] for r in controls]==[3,5,10,12])
    service=R["checked"](R["BANK"]/"s-screen-8192-01/verified.json",SERVICE)["summary"]
    R["require"](service["complete"] and service["processes"]==16)
    stages=service["by_arm"]["conventional"]["deadline"]["stages_ms"]
    return dict(earlier_quarters=controls,
        generation_floors={n:service_floor(n) for n in ("y-screen-8192-01","w-screen-32704-01")},
        fixed_trace_mean_ms=mean(r["fixed_trace_due_to_next_partial_end_ns"] for r in controls)/1e6,
        old_screen_advanced=old["advance"],winning_ordinals=old["winning_ordinals"],
        warm_32k_mean_queue_ms=old["earlier"]["w-screen-32704-01"]["generation_mean_queue_ms"],
        service_8k=dict(advanced=service["advance"],graph_ms=stages["graph"],eval_ms=stages["eval"],
            mean_service_excess_saved_ms=service["mean_service_excess_saved_ms"]),
        diagnostic_only=True,paired_p95_established=False)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))
