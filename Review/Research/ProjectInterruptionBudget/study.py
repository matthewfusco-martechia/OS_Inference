"""Independent held-deadline screen at the two twenty-layer checkpoints."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
from statistics import mean

HERE=Path(__file__).resolve().parent
SPLIT="71dbfe9cb107d8e70fbaaec5f01f79f591dbee41c6089c136283626155679926"
DIAG="7a635110cefb62cf7819cc65001eae4cb3bec434e6bb918724a35bcdb39b5a31"
GENERATOR="4512d93d20909971fb633b08bc5116a5ba37f6e270d82451865a8976e9191e1e"


def helper(path,expected):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("changed helper")
    return runpy.run_path(str(path))


Y=helper(HERE.parent/"ProjectDecodeYield/study.py",SPLIT)
D=helper(HERE/"review.py",DIAG)
Veto,Warm,L,check,encode,read,digest,PEAKS,DELAYS=(Y[k] for k in
    ("Veto","Warm","L","check","encode","read","digest","PEAKS","DELAYS"))
ARMS=("full","postnorm")


def unpack(e,data,arm):
    """Check first pending hint, single publication and real completion tags."""
    counts=[0,0]
    discarded=covered=0
    control=False
    target=[]
    for decoder in data["decoders"]:
        slot=decoder["slot"]
        name=("agent_a","agent_b")[slot]
        for step in decoder["veto"]["steps"]:
            blocks=step.pop("completed_blocks")
            split=arm=="postnorm" and step["rechecked"]
            lost="discarded_ns" in step
            check(type(blocks) is list and len(blocks)<=2 and
                  ((split and (lost or len(blocks)==2)) or (not split and not blocks)),"wrong boundary count")
            wanted=(name==e["route"]=="agent_a" and e["trigger"]=="token"
                    and not step["resumed"] and step["ordinal"]==e["value"])
            prev=step["attempt_ns"]
            for j,b in enumerate(blocks):
                check(type(b) is dict and set(b)=={"ready_ns","commit_ns","completed_ns","through_layer"}
                      and all(type(x) is int for x in b.values()) and b["through_layer"]==20*(j+1),
                      "wrong completion tag")
                ready,commit,end=(b[k] for k in ("ready_ns","commit_ns","completed_ns"))
                check(prev<ready<=commit<end<=step["encoded_ns"],"invalid partial timeline")
                prev=end
                stopped=lost and j==len(blocks)-1 and end==step["encoded_ns"]
                check(end<step["encoded_ns"] or stopped,"missing head submission")
                if e["route"]==name:
                    check(ready<=e["received_ns"],"work past pending receipt")
                    if e["received_ns"]<end:
                        check(stopped,"missed first eligible check")
                if wanted:
                    target.append(dict(through_layer=b["through_layer"],
                             commit_to_receipt_ns=e["received_ns"]-commit,
                             receipt_to_completed_ns=end-e["received_ns"]))
                    if stopped and commit<=e["received_ns"]<end:
                        covered=b["through_layer"]
            counts[slot]+=len(blocks)
            if lost:
                discarded+=20*len(blocks)
            if wanted and arm=="full" and not lost:
                times=e["agent_a"]["token_times_ns"]
                k=e["value"]
                control=(k<len(times) and step["committed_ns"]<=e["received_ns"]<times[k])
    return dict(partial_commands_A_B=counts,completed_blocks=sum(counts),
                recomputed_layers=discarded,covered_layer=covered,signal_windows=target,
                received_during_whole_step=control)


def wins(a,b):
    # A scheduling win needs both native windows and a shorter wait to actual
    # drain from both clocks. A faster wakeup or service alone cannot qualify.
    k=b["value"]
    return (a["received_during_whole_step"] and b["covered_layer"]=={8:20,16:40}[k]
            and b["detected_ordinal"]==k and a["detected_ordinal"] is not None and a["detected_ordinal"]>k
            and all(t["on_time_service"] for t in (a,b))
            and all(b["clocks"][key]<a["clocks"][key] for key in
                    ("submit_to_drain_ns","due_to_drain_ns","due_to_claim_ns"))
            and all(b[key]<a[key] for key in ("queue_ns","submit_ns","arrival_ns")))


def decision(rows,eligible):
    groups={(arm,mode):[r for r in rows if (r["arm"],r["mode"])==(arm,mode)]
            for arm in ARMS for mode in ("alone","decode")}
    check(all(len(g)==4 for g in groups.values()),"incomplete pairing")
    by_arm={}
    for (arm,mode),g in groups.items():
        by_arm.setdefault(arm,{})[mode]=dict(
            means_ms={k[:-3]:mean(x[k] for x in g)/1e6 for k in
                      ("arrival_ns","submit_ns","queue_ns","private_ns","finish_ns","late_ns")},
            peaks={k:max(x[k] for x in g) for k in PEAKS},
            **{k:sum(x[k] for x in g) for k in
               ("committed","completed_blocks","agent_commands","recomputed_layers","agent_layer_evaluations")})
    old,new=(groups[a,"decode"] for a in ARMS)
    pairs=[]
    for a,b in zip(old,new,strict=True):
        check(a["value"]==b["value"],"different arrival")
        pairs.append(dict(signal=a["value"],win=wins(a,b),layer=b["covered_layer"],
                  scheduled_saved_ns=a["arrival_ns"]-b["arrival_ns"],
                  full=a["clocks"],postnorm=b["clocks"]))
    winning=[x["signal"] for x in pairs if x["win"]]
    saved=mean(x["scheduled_saved_ns"] for x in pairs)
    stage=all(r["on_time_service"] for r in old+new)
    finish_ok=100*sum(x["finish_ns"] for x in new)<=105*sum(x["finish_ns"] for x in old)
    memory=[[mode,k] for mode in ("alone","decode") for k in PEAKS if
            100*by_arm["postnorm"][mode]["peaks"][k] > 102*by_arm["full"][mode]["peaks"][k]]
    passed=(eligible and stage and len(winning)>=3 and set(winning)=={8,16}
            and saved>=10_000_000 and finish_ok and not memory)
    return dict(by_arm=by_arm,winning_ordinals=winning,mean_arrival_saved_ms=saved/1e6,
                layer40_inflight=sum(b["covered_layer"]==40 and b["value"]==16 for b in new),
                pairs=pairs,completion_guard=finish_ok,all_in_stage=stage,memory_regressions=memory,
                advance=passed)


class Budget:
    name="postnorm"
    repo="missing-explicit-private-interruption-stage"
    profiles=("screen",)
    revision=Veto.revision
    source="f04c5edca84713376755000b075608f0da0c52a8a1b266365b47becdee8f5a0a"
    marker=b"PROJECT_INTERRUPT "
    purpose=("Recheck before and after layers 1–20 and 21–40, then before the head commit. "
             "8K G64 only. Four paired blocks. Require 3/4 wins including real in-flight hits "
             "at both 20 and 40, at least 10 ms mean saving, at most 5% completion and 2% "
             "peak growth. All late sends count. No p95 inference.")

    @staticmethod
    def files():
        read(HERE,"stage.py",GENERATOR)
        return dict(prior=Y["YieldStudy"].files(),inputs=D["PINS"],source=GENERATOR,
                    analysis=DIAG,policy=digest(read(HERE,"study.py")),layers=[20,40])

    @staticmethod
    def options(arm):
        check(arm in ARMS,"unknown interruption arm")
        return dict(Warm.options("one"),OS_PROJECT_VETO=arm,OS_PROJECT_INTERRUPTION_BUDGET="1")

    @staticmethod
    def schedule(n,profile):
        check(n==8192 and profile=="screen","only the reviewed 8K probe")
        jobs,arms=Veto.schedule(n,profile)
        return ([[k,label.replace("veto-","postnorm-"),mode,v] for k,label,mode,v in jobs],
                [ARMS[Y["V"]["ARMS"].index(a)] for a in arms])

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        data=deepcopy(marker)
        check(arm in ARMS and data["arm"]==arm and event["n"]==8192,"invalid arm or length")
        check(event["mode"]=="alone" or (event["mode"]=="decode" and
              event["value"] in DELAYS and event["trigger"] in ("token","missed")),"unknown signal")
        delay=DELAYS[event["value"]] if event["trigger"]=="token" else 0
        fields=unpack(event,data,arm)
        data["arm"]="recheck"
        base=Veto.verify(ctx,p,event,data,command,"recheck",ack)
        clocks=D["clocks"](event,delay)
        check(clocks["due_to_visible_ns"]==base["intended_ns"]-delay and
              clocks["submit_to_claim_ns"]==base["queue_ns"] and
              clocks["due_to_submit_ns"]==base["overshoot_ns"]-delay,"inconsistent due clock")
        return dict(base,**fields,scheduled_delay_ns=delay,clocks=clocks,
                    arrival_ns=clocks["due_to_visible_ns"],late_ns=clocks["due_to_submit_ns"],
                    agent_commands=base["committed"]+fields["completed_blocks"],
                    agent_layer_evaluations=40*base["committed"]+fields["recomputed_layers"])

    @staticmethod
    def outcome(rows,p):
        jobs,arms=Budget.schedule(p["n"],p["profile"])
        check(0<len(rows)<=16 and [r["command"] for r in rows]==jobs[:len(rows)] and
              [r["arm"] for r in rows]==arms[:len(rows)] and
              all((r["mode"],r["value"])==(r["command"][2],int(r["command"][3])) for r in rows),
              "changed registration")
        result=L["summary_common"](rows,p["n"],p["profile"])
        result.update(warmup_ids=sum(r["warmup_ids"] for r in rows),
                      complete=len(rows)==16,advance=False,paired_p95_established=False)
        if result["complete"]:
            correct=all(r["exact"]==r["jobs"] for r in rows)
            check(result["delivered_ids"]==560 and result["matched_active_states"]==32 and
                  result["warmup_ids"]==112,"unexpected delivery, active states or warmup count")
            result.update(decision(rows,result["eligible"] and correct))
        return result


if __name__=="__main__":
    L["cli"](Budget)
