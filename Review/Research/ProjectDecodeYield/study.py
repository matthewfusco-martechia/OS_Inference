"""A private chat arrives while a depth-one decoder is producing its next ID."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
from statistics import mean

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectPathCheck/veto.py"
if PARENT.resolve()!=PARENT or sha256(PARENT.read_bytes()).hexdigest()!="1d3bc2baab79bc8a58af58a6def43f2ba41c6bced3e07d39dd0e3f9a43889848":
    raise ValueError("wrong precommit controls")
V = runpy.run_path(str(PARENT))
Warm,Veto,L,check,encode,read,digest = [V[k] for k in ("Warm","Veto","L","check","encode","read","digest")]
ARMS = ("full","quarters")
DELAYS = {8:8_000_000,16:22_000_000}
PEAKS = V["PEAKS"]


def recover_blocks(event,marker,arm):
    """Validate the extra fields first. Retain all original step order and cursor checks."""
    total,abandoned,overlap,control = 0,0,False,False
    for decoder in marker["decoders"]:
        name = ("agent_a","agent_b")[decoder["slot"]]
        for item in decoder["veto"]["steps"]:
            blocks = item.pop("completed_blocks")
            check(type(blocks) is list and len(blocks)<=3,"block count")
            partial = arm=="quarters" and item["rechecked"]
            dropped = "discarded_ns" in item
            check((partial and (dropped or len(blocks)==3)) or (not partial and not blocks),
                  "inconsistent split count")
            previous = item["attempt_ns"]
            for i,b in enumerate(blocks):
                check(type(b) is dict and set(b)=={"ready_ns","commit_ns","completed_ns"} and
                      all(type(t) is int for t in b.values()),"partial timing schema")
                first,commit,done = (b[k] for k in ("ready_ns","commit_ns","completed_ns"))
                check(previous < first <= commit < done <= item["encoded_ns"], "out of order block")
                previous = done
                final = i+1==len(blocks)
                stopped = dropped and final and done==item["encoded_ns"]
                if event["route"]==name:
                    check(first<=event["received_ns"],"ignored pending ticket at split")
                    if event["received_ns"]<done:
                        check(stopped, "issued work after a pending ticket")
                check(done<item["encoded_ns"] or stopped,"missing final command")
            total += len(blocks)
            target=(name==event["route"]=="agent_a" and event["trigger"]=="token" and
                    not item["resumed"] and item["ordinal"]==event["value"])
            if arm=="full" and target and not dropped:
                k=item["ordinal"]
                times=event[name]["token_times_ns"]
                control=(k<len(times) and item["committed_ns"]<=event["received_ns"]<times[k])
            if dropped and blocks:
                abandoned += len(blocks)
                # Host brackets only. A hint may race with both commit and completed status.
                last=blocks[-1]
                overlap = (target and last["commit_ns"]<=event["received_ns"]<
                           last["completed_ns"]==item["encoded_ns"])
    return dict(completed_blocks=total,abandoned_blocks=abandoned,
                interrupted_in_partial_command=overlap,received_during_whole_step=control)


def decision(rows,eligible):
    groups = {(arm,mode):[r for r in rows if (r["arm"],r["mode"])==(arm,mode)]
              for arm in ARMS for mode in ("alone","decode")}
    check(all(len(g)==4 for g in groups.values()),"missing screen pair")
    reports = {}
    for (arm,mode),group in groups.items():
        reports.setdefault(arm,{})[mode]=dict(
            means_ms={k[:-3]:mean(r[k] for r in group)/1e6 for k in
                      ("arrival_ns","submit_ns","queue_ns","private_ns","finish_ns","late_ns")},
            peaks={k:max(r[k] for r in group) for k in PEAKS},
            full_steps=sum(r["committed"] for r in group),
            completed_blocks=sum(r["completed_blocks"] for r in group),
            recomputed_layers=10*sum(r["abandoned_blocks"] for r in group))
    old,new=(groups[a,"decode"] for a in ARMS)
    wins,saved=[],[]
    for a,b in zip(old,new,strict=True):
        check(a["value"]==b["value"],"different signal")
        saved.append(a["arrival_ns"]-b["arrival_ns"])
        if (a["received_during_whole_step"] and b["interrupted_in_partial_command"] and
            b["detected_ordinal"]==b["value"] and
            a["detected_ordinal"] is not None and a["detected_ordinal"]>a["value"] and
            all(a[k]>b[k] for k in ("queue_ns","submit_ns","arrival_ns"))):
            wins.append(b["value"])
    in_stage=all(r["on_time_service"] for r in old+new)
    finish_ok=100*sum(r["finish_ns"] for r in new)<=105*sum(r["finish_ns"] for r in old)
    memory=[[mode,k] for mode in ("alone","decode") for k in PEAKS if
            100*reports["quarters"][mode]["peaks"][k] > 102*reports["full"][mode]["peaks"][k]]
    # Informational only. A measured timing win cannot qualify a wrong agent answer.
    passed=(eligible and in_stage and len(wins)>=3 and set(wins)==set(DELAYS)
            and mean(saved)>=10_000_000 and finish_ok and not memory)
    return dict(by_arm=reports,winning_ordinals=wins,mean_arrival_saved_ms=mean(saved)/1e6,
                whole_step_receipts=sum(r["received_during_whole_step"] for r in old),
                partial_step_receipts=sum(r["interrupted_in_partial_command"] for r in new),
                arrival_saved_ms=[x/1e6 for x in saved],memory_regressions=memory,
                all_in_stage=in_stage,completion_guard=finish_ok,advance=passed)


class YieldStudy:
    name = "yield"
    repo = "missing-explicit-private-yield-stage"
    profiles = ("screen",)
    revision = Veto.revision
    source = "7bc7fb3e5014fdb384096451e52fdc799346087967248e0ccd38d5c97f1a837d"
    marker = b"PROJECT_YIELD "
    purpose = ("Full token vs ten-layer checks in the depth-one precommit decoder. Delayed sender at "
               "8+8ms, 16+22ms. Require 3/4 in-flight wins at both triggers, 10ms mean visible "
               "saving, <=5% completion and <=2% peak cost. Already seen data, no tail inference.")

    @staticmethod
    def files():
        return dict(precommit=Veto.files(),stage=digest(read(HERE,"stage.py")),
                    policy=digest(read(HERE,"study.py")),delay_ns={str(k):v for k,v in DELAYS.items()})

    @staticmethod
    def options(arm):
        check(arm in ARMS,"unrecognized decode split")
        return dict(Warm.options("one"),OS_PROJECT_VETO=arm)

    @staticmethod
    def schedule(n,profile):
        jobs, arms = Veto.schedule(n,profile)
        return ([[s,label.replace("veto-","yield-"),mode,k] for s,label,mode,k in jobs],
                [ARMS[V["ARMS"].index(arm)] for arm in arms])

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        data = deepcopy(marker)
        check(arm in ARMS and data.get("arm")==arm, "wrong native arm")
        check(event["mode"] in ("decode","alone") and (event["mode"]=="alone" or
              event["value"] in DELAYS and event["trigger"] in ("token","missed")),"unknown offset")
        delay = DELAYS[event["value"]] if event["trigger"]=="token" else 0
        info = recover_blocks(event,data,arm)
        # Both probes perform the original hint before the final command commit.
        data["arm"]="recheck"
        row = Veto.verify(ctx,p,event,data,command,"recheck",ack)
        check(row["overshoot_ns"]>=delay,"sender entered before its deadline")
        check(row["queue_ns"]>=0 and row["submit_ns"]>0,"unaccounted service")
        return dict(row,**info,scheduled_delay_ns=delay,arrival_ns=row["intended_ns"]-delay,
                    late_ns=row["overshoot_ns"]-delay)

    @staticmethod
    def outcome(rows,p):
        n,profile = p["n"],p["profile"]
        jobs,arms = YieldStudy.schedule(n,profile)
        check(0<len(rows)<=len(jobs) and [r["command"] for r in rows]==jobs[:len(rows)] and
              [r["arm"] for r in rows]==arms[:len(rows)] and
              all((r["mode"],r["value"])==(r["command"][2],int(r["command"][3])) for r in rows),
              "wrong screen order")
        out=L["summary_common"](rows,n,profile)
        out.update(complete=len(rows)==len(jobs),paired_p95_established=False,
                   warmup_ids=sum(r["warmup_ids"] for r in rows),advance=False)
        if out["complete"]:
            out.update(decision(rows,out["eligible"]))
        return out


if __name__=="__main__":
    L["cli"](YieldStudy)
