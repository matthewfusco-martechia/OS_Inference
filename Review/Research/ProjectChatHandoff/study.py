"""Optional sender screen for keeping immutable public wrappers across one chat."""
from copy import deepcopy
from pathlib import Path
import runpy
from statistics import mean

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"stage.py"))
V = S["V"]
L, Veto, Warm, check, digest, read = (V[k] for k in ("L","Veto","Warm","check","digest","read"))
ARMS = ("rebuild","park")
FLOOR = {8192:500_000,32704:1_500_000}  # nanoseconds
CLOCKS = ("release_start_ns","release_end_ns","rebind_start_ns","rebind_end_ns")


def window(event, data, arm):
    """Remove only the extra marker before the standard warmed decoder replay."""
    check(arm in ARMS and data.get("arm")==arm and type(data["decoders"]) is list,
          "unknown arm or trace")
    data["arm"]="recheck"  # both arms perform the parent precommit check
    result=dict(release_cost_ns=None,rebind_cost_ns=None,suspended_planes=0,wrapped_span_bytes=0)
    seen=False
    for dec in data["decoders"]:
        log=dec["veto"]
        times=log.pop("binding")
        name=("agent_a","agent_b")[dec["slot"]]
        job=event[name]
        k=job["requested_ordinal"]
        if job["native_resume_ns"] is None or k==1:
            check(times=={},"unexpected release")
            continue
        check(not seen and type(k) is int and 1<k<job["limit"] and event["route"]==name and
              job["drained_ordinal"]==k and dec["depth"]==1 and dec["initial"]==
              dict(submitted=k-1,waited=k-1,max_inflight=1),"invalid ring or repeated handoff")
        seen=True
        planes=240 if arm=="park" else 0
        check(type(times) is dict and set(times)==set(CLOCKS)|{"saved_planes","restored_planes"} and
              all(type(v) is int for v in times.values()) and
              times["saved_planes"]==planes==times["restored_planes"],"unproved exposure")
        a,b,c,d=(times[key] for key in CLOCKS)
        initial=[step for step in log["steps"] if not step["resumed"]]
        resumed=[step for step in log["steps"] if step["resumed"]]
        check(initial and resumed and 0<job["requested_ns"]<=a<b<=job["drained_ns"]<=
              event["chat"]["begin_ns"]<event["chat"]["return_ns"]<=job["native_resume_ns"]<=
              c<d<=resumed[0]["attempt_ns"] and
              initial[-1].get("discarded_ns",initial[-1].get("committed_ns"))<=a,
              "wrong release or rebind fence")
        pitch={8192:6144,32704:30720}[event["n"]]
        result.update(release_cost_ns=b-a,rebind_cost_ns=d-c,suspended_planes=planes,
                      wrapped_span_bytes=pitch*46080 if planes else 0)
    return result


def decision(rows,eligible,n):
    groups = {(arm,mode):[r for r in rows if (r["arm"],r["mode"])==(arm,mode)]
              for arm in ARMS for mode in ("alone","decode")}
    check(all(len(g)==4 for g in groups.values()),"incomplete matched blocks")
    reports={}
    for (arm,mode),group in groups.items():
        fields=("release_cost_ns","rebind_cost_ns","detection_to_drain_ns","queue_ns","private_ns",
                "first_delivery_ns","first_callback_ns","submit_ns","intended_ns","finish_ns")
        reports.setdefault(arm,{})[mode]=dict(
            means_ms={k[:-3]:mean(r[k] for r in group)/1e6 for k in fields
                      if all(r[k] is not None for r in group)},
            peaks={k:max(r[k] for r in group) for k in V["PEAKS"]})
    regressions=[[mode,k] for mode in ("alone","decode") for k in V["PEAKS"] if
                 reports["park"][mode]["peaks"][k]>reports["rebuild"][mode]["peaks"][k]]
    old,new=(groups[a,"decode"] for a in ARMS)
    idle,control=(groups[a,"alone"] for a in ARMS)
    def total(group,k):
        return sum(r[k] for r in group)
    check(all(tuple(r["value"] for r in g)==V["ORDINALS"] for g in (old,new)),"unmatched signal")
    all_early=all(r["arrival_in_encoding"] and r["on_time_service"] and
                  r["detected_ordinal"]==r["value"] and r["discarded"]==1 and
                  r["suspended_planes"]==(240 if r["arm"]=="park" else 0)
                  for r in old+new)
    critical=("release_cost_ns","detection_to_drain_ns","queue_ns","first_delivery_ns",
              "first_callback_ns","submit_ns","intended_ns")
    pairs=list(zip(old,new,strict=True))
    wins=[i for i,(a,b) in enumerate(pairs) if all(a[k] is not None and b[k] is not None
          and a[k]>b[k] for k in critical)]
    saved={k[:-3]:mean(a[k]-b[k] for a,b in pairs) for k in critical
           if all(r[k] is not None for r in old+new)}
    completion=100*total(new,"finish_ns")<=102*total(old,"finish_ns")
    direct=all(100*total(control,k)<=101*total(idle,k) for k in ("first_delivery_ns","submit_ns"))
    passed=(eligible and all_early and len(wins)>=3 and
            {old[i]["value"] for i in wins}=={8,16} and {i<2 for i in wins}=={False,True} and
            all(saved[k]>=FLOOR[n] for k in ("release_cost","first_delivery","intended")) and
            total(new,"rebind_cost_ns")<=total(old,"rebind_cost_ns") and
            completion and direct and not regressions)
    return dict(by_arm=reports,winning_blocks=wins,all_at_target=all_early,completion_guard=completion,
                mean_saved_ms={k:v/1e6 for k,v in saved.items()},direct_guard=direct,
                memory_regressions=regressions,advance=passed)


class Bindings:
    name="bindings"
    repo="requires-explicit-bindings-stage"
    profiles=("screen",)
    source=S["SOURCE"]
    revision=S["REVISION"]
    marker=b"PROJECT_BINDINGS "
    purpose=("Bounded wrapper suspension screen. Both arms use the same depth-one precommit hint. "
             "Four onset pairs at both signal ordinals with matched idle controls. Require 3/4 wins, "
             "0.5/1.5 ms mean savings in release, first ID and scheduled wait. No peak increase or "
             "new quality claims. No p95 inference.")

    @staticmethod
    def files():
        return dict(precommit=Veto.files(),stage=digest(read(HERE,"stage.py")),
                    guard=digest(read(HERE,"PublicBindings.hpp")),policy=digest(read(HERE,"study.py")))

    @staticmethod
    def options(arm):
        check(arm in ARMS,"unknown binding policy")
        return dict(Warm.options("one"),OS_PROJECT_BINDINGS=arm)

    @staticmethod
    def schedule(n,profile):
        jobs,arms=Veto.schedule(n,profile)
        return ([[s,label.replace("veto-","bindings-"),mode,k] for s,label,mode,k in jobs],
                [ARMS[V["ARMS"].index(a)] for a in arms])

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        data=deepcopy(marker)
        extra=window(event,data,arm)
        row=Veto.verify(ctx,p,event,data,command,"recheck",ack)
        return dict(row,**extra)

    @staticmethod
    def outcome(rows,p):
        n,profile=p["n"],p["profile"]
        jobs,arms=Bindings.schedule(n,profile)
        check(0<len(rows)<=len(jobs) and [r["command"] for r in rows]==jobs[:len(rows)] and
              [r["arm"] for r in rows]==arms[:len(rows)] and
              all((r["mode"],r["value"])==(r["command"][2],int(r["command"][3])) for r in rows),
              "wrong arm or command")
        out=L["summary_common"](rows,n,profile)
        out.update(complete=len(rows)==len(jobs),paired_p95_established=False,advance=False)
        if out["complete"]:
            out.update(decision(rows,out["eligible"],n))
        return out


if __name__=="__main__":
    L["cli"](Bindings)
