"""Counterbalance late-arriving private chats at a two-agent turnover."""
from functools import lru_cache
from pathlib import Path
from statistics import mean
import runpy

HERE = Path(__file__).resolve().parent
L = runpy.run_path(str(HERE/"sender_study.py"))
LIVE,read,digest,check = (L[k] for k in ("LIVE","read","digest","check"))
CHECKER = "aafdca35a88724d1d23100e7f5412255cf8716cf97e54c9ebbb81578a8b6aa42"


@lru_cache(maxsize=1)
def validator():
    read(LIVE,"check_handoff.py",CHECKER)
    return runpy.run_path(str(LIVE/"check_handoff.py"))["verify"]


class Handoff:
    name = "handoff"
    repo = "project-handoff"
    profiles = ("edge",)
    revision = "85663e375ed40262fd79482451d820dab896cb95"
    source = "28db6801e4791fb64e30348c96f6a3d31dbd40721fcb762e861639ded06873ab"
    purpose = ("Test at most one authorized original receipt between A's last poll and B's opening. "
               "Include each late run in the comparison. Report all waits separately from ordinary arrivals.")
    marker = None

    @staticmethod
    def files():
        read(LIVE,"check_handoff.py",CHECKER)
        return dict(verifier=CHECKER,policy=digest(read(HERE,"handoff.py")))

    @staticmethod
    def schedule(n,profile):
        check(n in (8192,32704) and profile=="edge","unregistered comparison")
        commands,arms = [],[]
        for i,(how,value) in enumerate([("decode",64),("decode",64),("deadline",250),
                                         ("decode",8),("decode",64),("decode",64)]):
            for mode in (("old","new") if i%2==0 else ("new","old")):
                commands.append(["interactive",f"edge-{n}-{len(commands):02}",how,str(value)])
                arms.append(mode)
        return commands,arms

    @staticmethod
    def options(arm):
        check(arm in ("old","new"),"unknown trial arm")
        return {"OS_PROJECT_HANDOFF":"1"} if arm=="new" else {}

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        check(marker is None and ("between" in event)==(arm=="new"),"missing or unexpected handoff evidence")
        f = validator() if arm=="new" else L["M"]["verifier"]()
        out = L["original"](ctx,p,event,command,f)
        late = command[-2:]==["decode","64"]
        check((out["trigger"]=="missed")==late,"wrong late trigger")
        if arm=="new":
            crosses = out["route"]=="agent_b" and event["received_ns"]<event["agent_b"]["opened_ns"]
            check(crosses==(event["between"] is not None),"missing or spurious transfer")
        return dict(out,late=late,crossed=event.get("between") is not None,
                    b_service_ns=event["agent_b"]["last_ns"]-event["agent_b"]["begin_ns"],
                    submit_to_open_ns=event["agent_b"]["opened_ns"]-event["submit_ns"])

    @staticmethod
    def outcome(rows,p):
        totals = L["summary_common"](rows,p["n"],p["profile"])
        complete = len(rows)==len(p["commands"])
        late = [x for x in rows if x["late"]]
        active = [x for x in rows if not x["late"]]
        arms = {}
        for arm in ("old","new"):
            subset = [x for x in late if x["arm"]==arm]
            if not subset:
                continue
            values = [v["intended_ns"]/1e6 for v in subset]
            arms[arm] = dict(late_runs=len(subset),transferred=sum(x["crossed"] for x in subset),
                         after_b=sum(x["route"]=="after_b" for x in subset),
                         deferred=sum(x["disposition"]=="deferred" for x in subset),
                         accepted_by_b=sum(x["route"]=="agent_b" and x["disposition"]=="served" for x in subset),
                         waits_ms=values,
                         last_s=[x["finish_ns"]/1e9 for x in subset],mean_wait_ms=mean(values),
                         elapsed_max_ms=max(values),max_queue_ms=max(x["queue_ns"] for x in subset)/1e6)
        result = dict(totals,complete=complete,late=arms,ordinary=len(active),
                      ordinary_on_time=sum(x["on_time_service"] for x in active),advance=False)
        if not complete:
            return result
        check(len(late)==8 and len(active)==4 and all(a["late_runs"]==4 for a in arms.values()),"missing pair")
        a,b = arms["old"],arms["new"]
        # Require actual new crossing evidence, at least one reproduced old deferral
        # and no delayed or dropped candidate. Never discard a fast control.
        passed = totals["eligible"] and result["ordinary_on_time"]==4 and a["after_b"]>=1 and (
            b["transferred"]>=1 and b["accepted_by_b"]==4 and not b["deferred"] and b["elapsed_max_ms"]<500 and
            b["mean_wait_ms"]<a["mean_wait_ms"] and mean(b["last_s"])<=1.10*mean(a["last_s"]))
        return dict(result,advance=passed,paired_p95_established=False,
                    intended_wait_delta_ms=b["mean_wait_ms"]-a["mean_wait_ms"],
                    scope="Four repeated missed-ordinal arrivals per arm, plus two ordinary controls each. "
                          "The thread scheduler can produce different submission orders.")


if __name__=="__main__":
    L["cli"](Handoff)
