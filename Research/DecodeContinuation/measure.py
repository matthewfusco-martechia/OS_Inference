"""Public summary audit, candidate schedule and extra one-step receipt checks."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
from statistics import mean

HERE=Path(__file__).resolve().parent
D=runpy.run_path(str(HERE/"stage.py"))
pinned,require=D["pinned"],D["require"]
Y=runpy.run_path(str(pinned(D["Y"]/"study.py",
                            "71dbfe9cb107d8e70fbaaec5f01f79f591dbee41c6089c136283626155679926")))
SUMMARIES={
    "w-generation-32704-01":"772b5fc369841a4cafccd6c3eeb2bee282dfb89c5b34e5f35a5d9c0b9ac7fb53",
    "y-screen-32704-01":"f484d64b2706d6af8f7d73fb1d88f2c3996c1ab76b12198edd46bde7c282b6a2",
    "y-screen-8192-01":"ec59babf0a01a680bcbb8aa948e96e45b19c334bac0d88e062a23497b76dc2b5",
    "v-screen-32704-01":"49e494eae53005e72ca4f42aed7e2bb59d5d8f3c1d3d301ec65c2d0e4da890e4",
}


def rows(tag):
    path=D["ROOT"]/"Review/docs/prefill/project-cycle2/evidence"/tag/"verified.json"
    doc=json.loads(pinned(path,SUMMARIES[tag]).read_bytes())
    require(doc["summary"]["complete"] is True,"incomplete panel")
    return doc["runs"]


def tail(sample):
    idle=[r for r in sample if r["mode"]=="alone"]
    load=[r for r in sample if r["mode"]=="decode"]
    require(len(sample)==200 and len(idle)==len(load)==100,"missing pair")
    require(all(sum(t["mode"]=="alone" for t in sample[j:j+2])==1 for j in range(0,200,2)),
            "pair mismatch")
    for r in sample:
        require(r["submit_ns"]+r["overshoot_ns"]==r["intended_ns"] and
                0<r["queue_ns"]<r["submit_ns"] and r["ticket_correct"],"changed chat")
    require(all(r["task_exact"]==dict(agent_a=False,agent_b=True,chat=True)
                and r["route"]=="agent_a" for r in load),"historical failure")
    by_clock={}
    for k in ("intended_ns","submit_ns"):
        solo=sorted(r[k] for r in idle)[94]
        busy=sorted(r[k] for r in load)[94]
        target=solo*11//10
        # Replace queue only, retaining each original service and producer delay.
        # At most five observations may exceed the cap at the nearest rank.
        allowances=sorted(target-(r[k]-r["queue_ns"]) for r in load)
        by_clock[k]=dict(idle_ns=solo,busy_ns=busy,target_ns=target,needed_ns=busy-target,
                         uniform_queue_allowance_ns=allowances[5],
                         misses_at_zero=sum(t<0 for t in allowances),
                         misses_at_20ms=sum(t<20_000_000 for t in allowances))
    return dict(pairs=len(load),by_clock=by_clock,
        queue_ns=mean(r["queue_ns"] for r in load),
        service_to_visible_ns=mean(r["submit_ns"]-r["queue_ns"] for r in load),
        max_retained_bytes=max(r["retention_bytes"] for r in load),wrong_a=len(load))


def audit():
    historical=tail(rows("w-generation-32704-01"))
    yield_cases={}
    for n in (8192,32704):
        sample=rows(f"y-screen-{n}-01")
        full,quarters=([r for r in sample if r["arm"]==arm and r["mode"]=="decode"]
                       for arm in ("full","quarters"))
        require([r["value"] for r in full]==[r["value"] for r in quarters]==[8,16,16,8],"wrong offsets")
        decision=Y["decision"](sample,True)
        layers=[10*r["abandoned_blocks"] for r in quarters]
        yield_cases[str(n)]=dict(completed_then_redone=layers,timing_screen=decision["advance"],
            submitted_commands=sum(r["committed"]+r["completed_blocks"] for r in quarters),
            full_arm_commands=sum(r["committed"] for r in full),redo_layers=sum(layers),
            scheduled_saving_ns=mean(a["arrival_ns"]-b["arrival_ns"] for a,b in zip(full,quarters)),
            full_queue_ns=[r["queue_ns"] for r in full],partial_queue_ns=[r["queue_ns"] for r in quarters],
            sent_late_ns=[r["late_ns"] for r in quarters],wrong_a=sum(not r["task_exact"]["agent_a"] for r in quarters),
            successful_interruptions=sum(r["interrupted_in_partial_command"] for r in quarters))
    v=rows("v-screen-32704-01")
    peaks={}
    for k in Y["PEAKS"]:
        def high(arm):return max(r[k] for r in v if r["mode"]=="decode" and r["arm"]==arm)
        peaks[k]=high("recheck")-high("old")
    return dict(warm=historical,quarters=yield_cases,recheck_minus_old_loaded_bytes=peaks,
                experiment_measured=False,authorization=False)


def schedule():
    """Commands only. No builder, enrollment, controller or dispatcher."""
    out=[]
    for i,k in enumerate((8,16,16,8)):
        jobs=[("alone",0),("decode",k)]
        arms=["full","quarters","retained"]
        for name,v in jobs if i in (0,2) else jobs[::-1]:
            for arm in arms if i in (0,1) else arms[::-1]:
                out.append((["interactive",f"continuation-32704-{len(out):02}",name,str(v)],arm))
    return out


def check_carry(event,marker,arm):
    """Validate the extra fields before delegating to all original split/command checks."""
    data=deepcopy(marker)
    require(arm in ("full","quarters","retained") and data["arm"]==arm,"wrong variant")
    total=saved=checked=0
    for d in data["decoders"]:
        slot=d["slot"]
        require(type(slot) is int and slot in (0,1),"invalid outer owner")
        agent=("agent_a","agent_b")[slot]
        job=event[agent]
        pending=None
        seen=set()
        for item in d["veto"]["steps"]:
            ident=(item["resumed"],item["step"])
            require(ident not in seen,"repeated attempt")
            seen.add(ident)
            present="carry" in item
            cut=10*len(item["completed_blocks"])
            dropped="discarded_ns" in item
            if pending is not None:
                k,layers=pending
                require(present and item["resumed"] is True and item["ordinal"]==k and
                        item["step"]==0 and not cut and not dropped,"resumed wrong prediction")
                expected=dict(restored_layers=layers,saved_layers=0,saved_bytes=0,
                              checked_bytes=layers*1152,private_entry=1)
                lo,hi=item["attempt_ns"],item["encoded_ns"]
                require(lo>=job["native_resume_ns"],"restore before grant")
                pending=None
                checked+=layers*1152
            elif arm=="retained" and dropped and cut:
                require(present and cut in (10,20,30) and not total and item["resumed"] is False and
                        d["depth"]==1 and event["route"]==agent and
                        job["requested_ordinal"]==job["drained_ordinal"]==item["ordinal"],
                        "unverified partial")
                expected=dict(saved_layers=cut,restored_layers=0,saved_bytes=20480+1152*cut,
                              checked_bytes=0,private_entry=0)
                lo,hi=job["requested_ns"],item["discarded_ns"]
                require(hi<=job["drained_ns"],"save too late")
                pending=(item["ordinal"],cut)
                total=cut
                saved=expected["saved_bytes"]
            else:
                require(not present,"extra suspension")
                continue
            record=item.pop("carry")
            require(type(record) is dict and type(record.get("carry_ns")) is int and
                    lo<=record["carry_ns"]<=hi,"invalid carry clock")
            expected["carry_ns"]=record["carry_ns"]
            require(Y["encode"](record)==Y["encode"](expected),"invalid saved state")
        require(pending is None,"lost continuation")
    if arm=="retained":
        data["arm"]="quarters"
    return data,dict(continued_layers=total,host_saved_bytes=saved,verified_row_bytes=checked)


def verify(ctx,plan,event,marker,command,arm,ack):
    """After an independent operator has bound the candidate source, build, arm and plan."""
    require(plan["n"]==32704 and (command,arm) in schedule(),"unregistered command")
    base,info=check_carry(event,marker,arm)
    row=Y["YieldStudy"].verify(ctx,plan,event,base,command,base["arm"],ack)
    discarded=10*row["abandoned_blocks"]
    require(info["continued_layers"]==(discarded if arm=="retained" else 0),"missing or extra cut")
    resumed=None
    if row["interrupted_in_partial_command"]:
        job=event["agent_a"]
        resumed=job["token_times_ns"][job["drained_ordinal"]]-job["native_resume_ns"]
        require(resumed>0,"missing remaining layers")
    return dict(row,arm=arm,command=command,resume_to_next_ns=resumed,
                redone_layers=discarded-info["continued_layers"],**info)


def decision(records):
    """Supplement to externally authenticated and replayed commands. No tail or admission decision."""
    require([(r["command"],r["arm"]) for r in records]==schedule(),"incomplete crossover")
    for r in records:
        require(r["command"][2:]==[r["mode"],str(r["value"])] and r["n"]==32704
                and r["all_visible"] and r["ticket_correct"] and r["sampled_below_12_gib"]
                and r["power"]=="AC Power" and r["swapouts"]==r["missed_polls"]==0
                and r["scheduled_delay_ns"]==Y["DELAYS"].get(r["value"],0)
                and r["intended_ns"]==r["arrival_ns"]+r["scheduled_delay_ns"]
                and all(0<r[k]<12*2**30 for k in Y["PEAKS"]),
                "unsafe or noncomparable job")
        if r["mode"]=="alone":
            require(r["route"]==r["phase"]=="alone" and r["task_exact"]==dict(chat=True)
                    and r["retention_bytes"]==23592960 and r["submit_ns"]==r["arrival_ns"]
                    and not r["continued_layers"] and not r["redone_layers"],"changed idle control")
        else:
            require(r["task_exact"]==dict(agent_a=False,agent_b=True,chat=True)
                    and r["phase"]=="decode" and r["on_time_service"] and r["native_resumed"]
                    and r["route"]=="agent_a" and r["late_ns"]>=0
                    and r["disposition"]=="served" and r["trigger"]=="token"
                    and r["overshoot_ns"]==r["late_ns"]+r["scheduled_delay_ns"]
                    and 0<r["queue_ns"]<r["submit_ns"]
                    and r["arrival_ns"]==r["late_ns"]+r["submit_ns"]
                    and r["submit_ns"]==r["private_ns"]+r["queue_ns"]
                    and r["retention_bytes"]==1675100160,"altered service")
    wins=[]; resumed=[]; gain=[]; stable=True
    for j in range(4):
        block=records[j*6:j*6+6]
        trio={r["arm"]:r for r in block if r["mode"]=="decode"}
        x,q,t=(trio[k] for k in ("full","quarters","retained"))
        exact=(t["interrupted_in_partial_command"] and t["continued_layers"] in (10,20,30)
               and not t["redone_layers"])
        gain.append(x["arrival_ns"]-t["arrival_ns"])
        if (x["received_during_whole_step"] and exact and
                all(t[k]<x[k] for k in ("queue_ns","submit_ns","arrival_ns"))):
            wins.append(j)
        if (exact and q["interrupted_in_partial_command"] and
                t["continued_layers"]==q["redone_layers"] and
                0<t["resume_to_next_ns"]<q["resume_to_next_ns"]):
            resumed.append(j)
        stable &= (exact and max(t["queue_ns"],t["arrival_ns"]-t["private_ns"])<=20_000_000 and
                   all(100*t[field]<=103*other[field] for field in ("finish_ns","background_ns")
                       for other in (x,q)))
    rises=[]
    for mode in ("decode","alone"):
        for key in Y["PEAKS"]:
            def high(arm): return max(r[key] for r in records if r["arm"]==arm and r["mode"]==mode)
            for arm in ("full","quarters"):
                delta=high("retained")-high(arm)
                if delta>0: rises.append([mode,key,arm,delta])
    # Slowing down the denominator never buys a mechanism pass.
    def solo(arm):
        return sum(r["submit_ns"] for r in records if r["mode"]=="alone" and r["arm"]==arm)
    stable &= solo("retained")<=min(solo("full"),solo("quarters"))
    # Any three blocks include both callbacks and both orders.
    ok=bool(stable and not rises and min(len(wins),len(resumed))>=3 and mean(gain)>=10_000_000)
    return dict(mechanism_only=ok,queue_wins=wins,faster_same_cut=resumed,
                mean_scheduled_gain_ns=mean(gain),memory_rises=rises,stable=stable,
                all_answers_correct=False,p95_established=False,release=False)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,sort_keys=True))
