"""Equal private warmup, depth-one versus depth-two decode, and user-visible tail latency."""
from functools import lru_cache
from pathlib import Path
from statistics import mean,median
import runpy

HERE = Path(__file__).resolve().parent
L = runpy.run_path(str(HERE/"sender_study.py"))
LIVE,read,digest,check = (L[k] for k in ("LIVE","read","digest","check"))
W = L["M"]["W"]
PIN = "39112c576a3025dea325015d400de665ce0ebf75e93d152d199924d7a4d14411"
SCENARIOS = (("alone",0),("deadline",250),("decode",8),("decode",16),
             ("deadline",1250),("decode",8),("decode",16),("alone",0))


@lru_cache(maxsize=1)
def checker():
    read(LIVE,"check_warm.py",PIN)
    return runpy.run_path(str(LIVE/"check_warm.py"))["verify"]


def arm_summary(rows):
    result = {}
    for arm in ("two","one"):
        mode = [x for x in rows if x["arm"]==arm]
        if not mode:
            continue
        lines = {}
        for key in ("alone","deadline","decode"):
            selected = [x for x in mode if x["mode"]==key]
            if selected:
                lines[key] = dict(n=len(selected),user_ms=mean(x["intended_ns"] for x in selected)/1e6,
                    submit_ms=mean(x["submit_ns"] for x in selected)/1e6,
                    queue_ms=mean(x["queue_ns"] for x in selected)/1e6,
                    pickup_ms=mean(x["submit_ns"]-x["queue_ns"] for x in selected)/1e6,
                    last_s=mean(x["finish_ns"] for x in selected)/1e9)
        result[arm] = lines
    return result


def gate(rows,summary,eligible):
    orders,wins,delivered = [],0,0
    for i in range(0,len(rows),2):
        a,b = rows[i:i+2]
        check(a["mode"]==b["mode"] and a["value"]==b["value"] and a["arm"]!=b["arm"],"unmatched arms")
        if a["mode"]=="decode":
            orders.append(a["arm"])
            two,one = (a,b) if a["arm"]=="two" else (b,a)
            wins += int(one["queue_ns"]<two["queue_ns"])
            delivered += int(one["intended_ns"]<two["intended_ns"])
    check(orders.count("one")==orders.count("two")==2,"unbalanced depth comparison")
    two,one = (summary[k]["decode"] for k in ("two","one"))
    saved = two["user_ms"]-one["user_ms"]
    exposure = one["last_s"]/two["last_s"]
    ordinary = all(r["on_time_service"] for r in rows if r["mode"]!="alone")
    passed = eligible and ordinary and wins>=3 and delivered>=3 and saved>=10 and exposure<=1.10
    return dict(queue_wins=wins,user_wins=delivered,mean_wait_saved_ms=saved,completion_ratio=exposure,
                ordinary_delivered=ordinary,advance_prompt=eligible and ordinary,advance_generation=eligible and ordinary,
                use_one_for_generation=passed)


class Warm:
    name = "warm"
    repo = "project-warm-interactive"
    profiles = ("screen","prompt","generation","original-generation")
    revision = "a311ca24dce1a32eb735c7ffcaabb09661963a8d"
    source = "24a4b527354420977908f0ac3ae8cda5b6aeb3d23b6709e45e6ce5b193c53c1c"
    purpose = ("Same private warmup in every fresh process. Reset and prove zero retained history. "
               "Screen both decoder depths. Require 100 matched direct and loaded pairs per stage for p95.")
    marker = b"PROJECT_WARM "

    @staticmethod
    def files():
        read(LIVE,"check_warm.py",PIN)
        return dict(verifier=PIN,policy=digest(read(HERE,"warm.py")))

    @staticmethod
    def schedule(n,profile):
        check(n in (8192,32704) and profile in Warm.profiles,"unknown warm study")
        if profile!="screen":
            key = "generation" if profile=="original-generation" else profile
            commands = W["schedule"](n,key)
            return commands,["one" if profile=="generation" else "two"]*len(commands)
        commands,arms = [],[]
        for i,(kind,value) in enumerate(SCENARIOS):
            for mode in (("two","one") if i%2==0 else ("one","two")):
                commands.append(["interactive",f"warm-{n}-{len(commands):02}",kind,str(value)])
                arms.append(mode)
        return commands,arms

    @staticmethod
    def options(arm):
        check(arm in ("one","two"),"unknown in-flight cap")
        return dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING=arm)

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        def verify(x,refs,label):
            return checker()(x,refs,label,marker,arm)
        out = L["original"](ctx,p,event,command,verify)
        check(marker["after"]["at_ns"]<=ack,"late lifetime counter")
        before,after,pre = (marker[k] for k in ("before","after","preload"))
        check(pre["retained_bytes"]==0 and event["clock_ns"]>before["at_ns"],"charged warm state")
        extra = dict(lifetime_rss_bytes=after["peak_resident_bytes"],
                     lifetime_footprint_bytes=after["peak_footprint_bytes"],
                     initial_rss_bytes=before["peak_resident_bytes"],
                     warmup_ns=pre["reset_ns"]-pre["start_ns"],
                     warmup_ids=len(pre["ids"]),warmup_reused=pre["reused"])
        if out["mode"]!="alone":
            a = event["agent_a"]
            extra.update(agent_a_first_ns=a["first_ns"]-a["begin_ns"],
                         agent_a_visible_ns=a["visible_ns"]-a["begin_ns"],
                         latest_drained=a["drained_ordinal"],after_signal=a["drained_ordinal"]-out["value"]
                         if out["trigger"]=="token" else None,
                         decode_depth=marker["decoders"][0]["depth"])
        return dict(out,**extra)

    @staticmethod
    def outcome(rows,p):
        n,profile = p["n"],p["profile"]
        totals = L["summary_common"](rows,n,profile)
        complete = len(rows)==len(p["commands"])
        summary = arm_summary(rows)
        peak_rss = max(r["lifetime_rss_bytes"] for r in rows)/2**30
        peak_footprint = max(r["lifetime_footprint_bytes"] for r in rows)/2**30
        totals.update(complete=complete,means=summary,paired_p95_established=False,
                      lifetime_peak_rss_gib=peak_rss,lifetime_peak_footprint_gib=peak_footprint,
                      warmup_ids=sum(r["warmup_ids"] for r in rows),warmup_reused=sum(r["warmup_reused"] for r in rows),
                      warmup_ms=median(r["warmup_ns"] for r in rows)/1e6)
        if profile=="screen":
            if complete:
                totals.update(gate(rows,summary,totals["eligible"]))
            return totals
        key = "generation" if profile=="original-generation" else profile
        perf = W["summarize"](rows,n,key)
        totals.update(perf,profile=profile)
        if complete:
            loaded = [x for x in rows if x["mode"]!="alone"]
            totals.update(correct_per_minute=60e9*sum(x["exact"] for x in loaded)/sum(
                             x["service_ns"] for x in loaded),
                          aggregate_generated_per_s=1e9*sum(x["tokens"] for x in loaded)/sum(
                             x["service_ns"] for x in loaded),
                          p95_queue_ms=sorted(x["queue_ns"] for x in loaded)[94]/1e6,
                          p95_pickup_ms=sorted(x["submit_ns"]-x["queue_ns"] for x in loaded)[94]/1e6)
        return totals


if __name__=="__main__":
    L["cli"](Warm)
