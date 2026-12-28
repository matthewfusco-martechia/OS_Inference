"""Paired finer-grained admission with the same private preload, cap and natural controls."""
from functools import lru_cache
from pathlib import Path
from statistics import mean
import runpy

HERE = Path(__file__).resolve().parent
L = runpy.run_path(str(HERE/"sender_study.py"))
LIVE,read,digest,check = (L[k] for k in ("LIVE","read","digest","check"))
CHECKER = "655a15b961c8e768b422cf2b646c081bc05b2f8b33f99e10066266f9df85fd98"
W = L["M"]["W"]
# Stratify across the same interval tested in the 100-pair prompt workload.
DEADLINES = (50,848,442,1240,246,1030,638,1436)


@lru_cache(maxsize=1)
def validator():
    read(LIVE,"check_boundaries.py",CHECKER)
    return runpy.run_path(str(LIVE/"check_boundaries.py"))["verify"]


def screen(rows,ready):
    res = {}
    wins = 0
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        base,fine = (a,b) if a["arm"]=="base" else (b,a)
        check(base["arm"]=="base" and fine["arm"]=="fine" and base["value"]==fine["value"],
              "different prompt arrivals")
        wins += int(fine["intended_ns"]<base["intended_ns"])
    for arm in ("base","fine"):
        jobs=[x for x in rows if x["arm"]==arm]
        check(len(jobs)==len(DEADLINES) and tuple(x["value"] for x in jobs)==DEADLINES,"missing pair")
        res[arm] = dict(user_ms=mean(x["intended_ns"] for x in jobs)/1e6,
                        queue_ms=mean(x["queue_ns"] for x in jobs)/1e6,
                        agent_a_s=mean(x["first_ns"] for x in jobs)/1e9,
                        agent_b_s=mean(x["hit_ns"] for x in jobs)/1e9,
                        finish_s=mean(x["finish_ns"] for x in jobs)/1e9)
    base,fine = res["base"],res["fine"]
    improvement=base["user_ms"]-fine["user_ms"]
    extra=sum(x["extra_pickup"] for x in rows)
    guard=all(fine[k]<=1.03*base[k] for k in ("agent_a_s","agent_b_s","finish_s"))
    return dict(means=res,extra_claims=extra,scheduled_wins=wins,user_ms_saved=improvement,
                completion_guard=guard,advance=ready and guard and extra>=2 and wins>=5 and
                improvement>=5 and fine["queue_ms"]<base["queue_ms"])


class Boundaries:
    name = "boundaries"
    repo = "project-prompt-boundaries"
    profiles = ("screen","prompt")
    revision = "55a4da56814f2b356a10a2c25515bc1273cd73fe"
    source = "7b8a66cdb8cd6d1d2ccb48021e39d367a96311b46dadda5fb5a7db78c48e3ae7"
    purpose = ("Check extra synchronized opportunities in the first unresolved chunk. "
               "Depth two, original prompt widths and ordinary natural responses in each process.")
    marker = b"PROJECT_BOUNDARIES "

    @staticmethod
    def files():
        read(LIVE,"check_boundaries.py",CHECKER)
        return dict(verifier=CHECKER,policy=digest(read(HERE,"boundaries.py")))

    @staticmethod
    def schedule(n,profile):
        check(n in (8192,32704) and profile in Boundaries.profiles,"invalid scheduling test")
        if profile=="prompt":
            jobs=W["schedule"](n,"prompt")
            return jobs,["fine"]*len(jobs)
        commands,arms=[],[]
        for i,t in enumerate(DEADLINES):
            for arm in (("base","fine") if i%2==0 else ("fine","base")):
                commands.append(["interactive",f"poll-{n}-{len(arms):02}","deadline",str(t)])
                arms.append(arm)
        return commands,arms

    @staticmethod
    def options(arm):
        check(arm in ("base","fine"),"wrong poll mode")
        return dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING="two",OS_PROJECT_BOUNDARIES=arm)

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        info = {}
        def verify(row,refs,label):
            witness=validator()(row,refs,label,marker,arm)
            info.update(witness)
            return witness
        out=L["original"](ctx,p,event,command,verify)
        before,after,pre=(marker[k] for k in ("before","after","preload"))
        check(after["at_ns"]<=ack and event["clock_ns"]>before["at_ns"] and pre["retained_bytes"]==0,
              "invalid service boundary")
        extra=dict(extra_pickup=info["extra_pickup"],claim_code=info["pickup_layer"],
                   lifetime_rss_bytes=after["peak_resident_bytes"],
                   lifetime_footprint_bytes=after["peak_footprint_bytes"],
                   warmup_ns=pre["reset_ns"]-pre["start_ns"],warmup_ids=len(pre["ids"]))
        if out["mode"]!="alone":
            a,b=event["agent_a"],event["agent_b"]
            extra.update(first_ns=a["first_ns"]-a["begin_ns"],hit_ns=b["first_ns"]-b["begin_ns"])
            out["on_time_service"] = bool(out["on_time_service"] and out["phase"]=="prefill"
                and a["resume_ns"] is not None and a["resume_ns"]<=a["first_ns"])
        return dict(out,**extra)

    @staticmethod
    def outcome(rows,p):
        n,profile=p["n"],p["profile"]
        jobs,arms=Boundaries.schedule(n,profile)
        check(0<len(rows)<=len(jobs) and [r["command"] for r in rows]==jobs[:len(rows)]
              and [r["arm"] for r in rows]==arms[:len(rows)],"changed command, arm or order")
        out=L["summary_common"](rows,n,profile)
        complete=len(rows)==len(jobs)
        ready=out["eligible"] and all(x["on_time_service"] for x in rows if x["mode"]!="alone")
        out.update(complete=complete,advance=False,paired_p95_established=False,all_in_stage=ready,
                   lifetime_peak_rss_gib=max(x["lifetime_rss_bytes"] for x in rows)/2**30,
                   lifetime_peak_footprint_gib=max(x["lifetime_footprint_bytes"] for x in rows)/2**30,
                   extra_claims=sum(x["extra_pickup"] for x in rows))
        if profile=="screen":
            if complete:
                out.update(screen(rows,ready))
            return out
        out.update(W["summarize"](rows,n,profile))
        if complete:
            loaded=[x for x in rows if x["mode"]!="alone"]
            out["correct_per_minute"]=60e9*sum(x["exact"] for x in loaded)/sum(x["service_ns"] for x in loaded)
        return out


if __name__=="__main__":
    L["cli"](Boundaries)
