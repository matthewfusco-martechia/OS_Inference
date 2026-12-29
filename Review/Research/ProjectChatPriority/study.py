"""Same sender in both arms. Reuse the frozen warm, veto and natural-answer checks."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
from statistics import mean

HERE=Path(__file__).resolve().parent


def pinned(name,expected):
    path=HERE.parent/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("wrong "+name)
    return runpy.run_path(str(path))


Y=pinned("ProjectDecodeYield/study.py","71dbfe9cb107d8e70fbaaec5f01f79f591dbee41c6089c136283626155679926")
OLD=pinned("ProjectInterruptionBudget/review.py","7a635110cefb62cf7819cc65001eae4cb3bec434e6bb918724a35bcdb39b5a31")
L,Veto,Warm,check,read,digest,DELAYS,PEAKS=(Y[k] for k in
    ("L","Veto","Warm","check","read","digest","DELAYS","PEAKS"))
STAGE=runpy.run_path(str(HERE/"stage.py"))
ARMS=("quarters","pipeline")


def sender(event,timer):
    token=event["trigger"]=="token"
    delay=DELAYS[event["value"]] if token else 0
    if token:
        check(type(timer) is dict and set(timer)=={"due_ns","armed_ns","wake_ns"} and
              all(type(t) is int for t in timer.values()),"missing detached timer")
        due,armed,wake=(timer[k] for k in ("due_ns","armed_ns","wake_ns"))
        at=event["signal_ns"]
        check(at+delay==due and at<=armed<=wake<=event["submit_ns"] and wake>=due,
              "wrong timer anchor")
        detail=dict(signal_to_arm_ns=armed-at,timer_late_ns=wake-max(due,armed),
                    wake_to_submit_ns=event["submit_ns"]-wake)
    else:
        check(timer is None,"timer on idle or missed signal")
        detail=dict(signal_to_arm_ns=None,timer_late_ns=None,wake_to_submit_ns=None)
    return dict(OLD["clocks"](event,delay),scheduled_delay_ns=delay,**detail)


def verify_step(item,pipe,receipt):
    """Remove only the extension fields. The original veto checker replays the rest."""
    blocks=item.pop("completed_blocks")
    prepared=item.pop("prepared_ns")
    layer=item.pop("prepared_layer")
    first,end=item["attempt_ns"],item["encoded_ns"]
    drop="discarded_ns" in item
    limit=(8 if pipe else 3) if item["rechecked"] else 0
    stride=5 if pipe else 10
    check(type(blocks) is list and len(blocks)<=limit and (drop or len(blocks)==limit)
          and type(layer) is int and type(prepared) is int and first<prepared<=end,"incomplete split")
    # The original quarter path performs an immediate post-wait hint too.
    post=False
    prior=None
    for j,b in enumerate(blocks):
        check(type(b) is dict and set(b)=={"ready_ns","checked_ns","commit_ns","completed_ns",
              "through_layer"} and all(type(t) is int for t in b.values())
              and b["through_layer"]==(j+1)*stride,"invalid cut")
        ready,gated,commit,done=(b[k] for k in ("ready_ns","checked_ns","commit_ns","completed_ns"))
        final=j+1==len(blocks)
        post=not pipe and final and done==end and drop and prepared==ready and layer==b["through_layer"]
        check(first<ready<=gated<=commit<done<=end and (pipe or ready==gated),"impossible block clock")
        if prior:
            if pipe:
                check(prior["commit_ns"]<ready<=prior["completed_ns"]<=gated,"unsafe overlap")
            else:
                check(prior["completed_ns"]<ready,"control encoded ahead")
        if receipt is not None:
            check(gated<=receipt,"issued across receipt")
            if receipt<done:
                check(final and drop and (pipe or post),"failed to observe queued ticket")
        prior=b
    if not post:
        check(layer==((len(blocks)+1)*stride if len(blocks)<limit else 0),"invalid unsubmitted command")
        if prior and pipe:
            check(prior["commit_ns"]<prepared<=prior["completed_ns"]<=end,"unproven final drain")
        elif prior:
            check(prior["completed_ns"]<prepared,"unaccounted final encode")
        if not pipe and layer:
            check(prepared==end,"changed precommit check")
    if drop:
        check(receipt is not None,"discard without receipt")
    inside=(drop and prior is not None and prior["commit_ns"]<=receipt<prior["completed_ns"])
    prepared_work=0
    if drop and not post:
        prepared_work=(layer or 40)-len(blocks)*stride
    return dict(blocks=len(blocks),inside=inside,discarded_layers=prepared_work,
                repeated_layers=len(blocks)*stride if drop else 0,
                discarded_head=int(drop and not layer),through=layer,post=post)


def recover(event,marker,arm):
    result=dict(completed_blocks=0,recomputed_layers=0,unused_encoded_layers=0,
                unused_heads=0,receipt_in_partial=False,receipt_in_final=False,
                interruption_block=None,unsubmitted_layer=None,post_drain_stop=False)
    for decoder in marker["decoders"]:
        name=("agent_a","agent_b")[decoder["slot"]]
        receipt=event["received_ns"] if event["route"]==name else None
        for item in decoder["veto"]["steps"]:
            detail=verify_step(item,arm=="pipeline",receipt)
            result["completed_blocks"]+=detail["blocks"]
            result["recomputed_layers"]+=detail["repeated_layers"]
            result["unused_encoded_layers"]+=detail["discarded_layers"]
            result["unused_heads"]+=detail["discarded_head"]
            if "discarded_ns" in item:
                result.update(interruption_block=detail["blocks"],post_drain_stop=detail["post"],
                              unsubmitted_layer=None if detail["post"] else detail["through"])
            if (event["route"]==name=="agent_a" and event["trigger"]=="token" and
                    item["ordinal"]==event["value"] and not item["resumed"]):
                times=event[name]["token_times_ns"]
                k=item["ordinal"]
                result.update(receipt_in_partial=detail["inside"],
                              receipt_in_final=("committed_ns" in item and k<len(times)
                                                and item["committed_ns"]<=receipt<times[k]))
    return result


def decision(rows,eligible):
    groups={(arm,mode):[r for r in rows if (r["arm"],r["mode"])==(arm,mode)]
            for arm in ARMS for mode in ("alone","decode")}
    check(all(len(g)==4 for g in groups.values()),"incomplete comparison")
    reports={}
    for (arm,mode),g in groups.items():
        reports.setdefault(arm,{})[mode]=dict(
            means_ms={k[:-3]:mean(r[k] for r in g)/1e6 for k in (
                "due_to_submit_ns","timer_late_ns","due_to_drain_ns","submit_to_drain_ns",
                "due_to_claim_ns","queue_ns","claim_to_callback_ns","private_ns","submit_ns",
                "due_to_visible_ns","finish_ns") if all(r.get(k) is not None for r in g)},
            peaks={k:max(r[k] for r in g) for k in PEAKS},
            work={k:sum(r[k] for r in g) for k in ("committed","discarded","completed_blocks",
                  "recomputed_layers","unused_encoded_layers","unused_heads")})
    old,new=[groups[a,"decode"] for a in ARMS]
    idle0,idle1=[groups[a,"alone"] for a in ARMS]
    wins=[]
    pairs=[]
    strict=("due_to_drain_ns","submit_to_drain_ns","due_to_claim_ns","queue_ns",
            "submit_ns","due_to_visible_ns")
    for a,b,c,d in zip(old,new,idle0,idle1,strict=True):
        check(a["value"]==b["value"],"mismatched deadlines")
        improvements={k:a[k]-b[k] for k in strict if k in a and k in b}
        # No credit for a shift in producer timing or private MLX service alone.
        atom=(a["receipt_in_partial"] or a["receipt_in_final"])
        credited=(atom and b["receipt_in_partial"] and b["detected_ordinal"]==b["value"] and
                  all(improvements.get(k,0)>0 for k in strict))
        if credited:
            wins.append(b["value"])
        pairs.append(dict(value=b["value"],won=credited,changes_ns=improvements,
            prior_excess_ns=a["due_to_visible_ns"]-c["submit_ns"],
            excess_ns=b["due_to_visible_ns"]-d["submit_ns"],
            within_110=(10*b["due_to_visible_ns"]<=11*d["submit_ns"])))
    memory=[[mode,k] for mode in ("alone","decode") for k in PEAKS if
            100*reports["pipeline"][mode]["peaks"][k]>102*reports["quarters"][mode]["peaks"][k]]
    finish=100*sum(r["finish_ns"] for r in new)<=105*sum(r["finish_ns"] for r in old)
    idle=100*sum(r["submit_ns"] for r in idle1)<=102*sum(r["submit_ns"] for r in idle0)
    schedule=all(r["on_time_service"] for r in old+new)
    means={k:mean(p["changes_ns"][k] for p in pairs)/1e6 for k in strict
           if all(k in p["changes_ns"] for p in pairs)}
    reduction=all(means.get(k,0)>=2.0 for k in strict)
    passed=(eligible and schedule and finish and idle and not memory and reduction and
            len(wins)>=3 and set(wins)==set(DELAYS) and all(p["within_110"] for p in pairs))
    return dict(by_arm=reports,pairs=pairs,winning_ordinals=wins,mean_saved_ms=means,
                memory_regressions=memory,completion_guard=finish,idle_guard=idle,
                all_in_stage=schedule,advance=passed)


class Priority:
    name="chat-priority"
    profiles=("screen",)
    repo="missing-explicit-priority-stage"
    revision=Veto.revision
    source=STAGE["SOURCE"]
    marker=b"PROJECT_PRIORITY "
    purpose=("Strict identical detached timer. 8K warmed quarters versus encode-ahead with one partial "
             "command. Require 3/4 witnessed wins at both triggers, >=2ms mean saved from due and "
             "submit through drain, pickup and visible text. Every candidate within 1.10x idle. "
             "No p95 inference. Finish +5%, idle and peaks +2% maximum. Exact controls required.")

    @staticmethod
    def files():
        return dict(parent=Y["YieldStudy"].files(),policy={k:digest(read(HERE,k))
            for k in ("stage.py","study.py","Flight.hpp.in","Gate.hpp.in")},
            clock_helper=digest(read(HERE.parent/"ProjectInterruptionBudget","review.py")),
            timer="strict absolute deadline, no spin")

    @staticmethod
    def options(arm):
        check(arm in ARMS,"wrong priority arm")
        return dict(Warm.options("one"),OS_PROJECT_VETO=arm,OS_PROJECT_CHAT_PRIORITY="1")

    @staticmethod
    def schedule(n,profile):
        check(n==8192 and profile=="screen","8K only")
        jobs,arms=Y["YieldStudy"].schedule(n,profile)
        return ([[s,label.replace("yield-","priority-"),mode,k] for s,label,mode,k in jobs],
                [ARMS[Y["ARMS"].index(arm)] for arm in arms])

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        data=deepcopy(marker)
        check(arm in ARMS and data.get("arm")==arm and event["n"]==8192,"wrong native probe")
        check(event["mode"]=="alone" or (event["mode"]=="decode" and event["value"] in DELAYS
              and event["trigger"] in ("token","missed")),"wrong timing")
        clocks=sender(event,data.pop("timer"))
        details=recover(event,data,arm)
        data["arm"]="recheck"
        row=Veto.verify(ctx,p,event,data,command,"recheck",ack)
        check(row["queue_ns"]==clocks["submit_to_claim_ns"] and
              row["private_ns"]==clocks["claim_to_visible_ns"] and
              row["intended_ns"]==clocks["due_to_visible_ns"]+clocks["scheduled_delay_ns"],
              "unaccounted wait")
        return dict(row,**clocks,**details)

    @staticmethod
    def outcome(rows,p):
        jobs,arms=Priority.schedule(p["n"],p["profile"])
        check(0<len(rows)<=len(jobs) and [r["command"] for r in rows]==jobs[:len(rows)] and
              [r["arm"] for r in rows]==arms[:len(rows)] and
              all((r["mode"],r["value"])==(r["command"][2],int(r["command"][3])) for r in rows),
              "unexpected screen order")
        out=L["summary_common"](rows,p["n"],p["profile"])
        out.update(complete=len(rows)==len(jobs),paired_p95_established=False,
                   warmup_ids=sum(r["warmup_ids"] for r in rows),advance=False)
        if out["complete"]:
            exact=(out["all_correct"]==out["matched_active_states"]==32 and out["delivered_ids"]==560
                   and out["warmup_ids"]==112)
            out.update(all_targets_correct=exact)
            out.update(decision(rows,out["eligible"] and exact))
        return out


if __name__=="__main__":
    L["cli"](Priority)
