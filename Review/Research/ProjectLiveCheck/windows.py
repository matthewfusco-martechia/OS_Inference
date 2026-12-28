"""Asynchronous-only design, independent of the scheduling and capture implementation."""
from collections import Counter
from math import ceil
from statistics import median

N = (8192,32704)
ALONE = ("alone",0)
PROFILES = ("pilot","prompt","generation")
# Direct control before and after. The last three arrivals are boundary probes.
# The 32K A control stops at ID 21. A notification after ID 20 is a useful
# terminal-drain control but cannot demonstrate an actual resumed prediction.
PILOT = [ALONE,("deadline",250),("decode",8),("deadline",1250),("decode",16),
         ("deadline",0),("decode",20),("decode",64),ALONE]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def schedule(n,profile):
    check(n in N and profile in PROFILES,"unknown profile")
    if profile=="pilot":
        jobs = PILOT
    else:
        jobs = []
        for j in range(100):
            # Match both arms and both orderings, with no post-hoc choice of offset.
            k = (37*j+11)%100
            trigger = ("deadline",50+14*k) if profile=="prompt" else ("decode",8 if (k//2)%2==0 else 16)
            jobs.extend([ALONE,trigger] if j%2==0 else [trigger,ALONE])
    return [["interactive",f"sender-{n}-{profile}-{i:03}",mode,str(value)] for i,(mode,value) in enumerate(jobs)]


def latency(ns):
    check(ns and all(type(t) is int and t>0 for t in ns),"missing latency")
    values = [x/1e6 for x in ns]
    return dict(n=len(ns),median_ms=median(values),p95_ms=sorted(values)[ceil(.95*len(values))-1],
                maximum_ms=max(values),over_300ms=sum(t>300 for t in values))


def compare(pairs,measure):
    check(all(len(pair)==2 and sum(x["mode"]=="alone" for x in pair)==1 for pair in pairs),"unpaired")
    a = latency([r[measure] for pair in pairs for r in pair if r["mode"]=="alone"])
    b = latency([r[measure] for pair in pairs for r in pair if r["mode"]!="alone"])
    return dict(reference=a,agents=b,ratio=b["p95_ms"]/a["p95_ms"],
                delta_ms=b["p95_ms"]-a["p95_ms"])


def tails(pairs,measure):
    all_pairs = compare(pairs,measure)
    blocks = [compare(pairs[i:i+10],measure) for i in range(0,100,10)]
    omit = [compare(pairs[:i]+pairs[i+10:],measure)["ratio"] for i in range(0,100,10)]
    return dict(all_pairs,blocks=blocks,delete_ten_range=[min(omit),max(omit)],
                alone_first=compare(pairs[::2],measure),agents_first=compare(pairs[1::2],measure))


def summarize(rows,n,profile):
    jobs = schedule(n,profile)
    check(len(rows)<=len(jobs) and all(r["command"]==cmd for r,cmd in zip(rows,jobs)),
          "workload drift")
    check(all(r["mode"]==cmd[2] and r["value"]==int(cmd[3]) and r["n"]==n
              for r,cmd in zip(rows,jobs)),"changed inputs")
    complete = len(rows)==len(jobs)
    direct = [r for r in rows if r["mode"]=="alone"]
    loaded = [r for r in rows if r["mode"]!="alone"]
    check(rows and all(0<r["queued_at_ns"]<=r["visible_at_ns"] and
              r["visible_at_ns"]-r["queued_at_ns"]==r["submit_ns"]>0 and
              r["intended_ns"]>=r["submit_ns"] and r["intended_ns"]-r["submit_ns"]==r["overshoot_ns"] and
              0<=r["queue_ns"]<=r["submit_ns"] for r in rows),"incorrect service clock")
    check(all(r["intended_ns"]==r["submit_ns"] and r["route"]=="alone" for r in direct),
          "unmatched direct clock")
    ordinary = [r for r in loaded if (r["value"] in (250,1250) and r["mode"]=="deadline") or
                (r["value"] in (8,16) and r["mode"]=="decode")]
    eligible = all(r["ticket_correct"] and r["all_visible"] and r["sampled_below_12_gib"] and
                   not r["missed_polls"] and not r["swapouts"] for r in rows)
    out = dict(n=n,profile=profile,complete=complete,processes=len(rows),standalone=len(direct),
               loaded=len(loaded),delivered_ids=sum(r["tokens"] for r in rows),
               matched_active_states=sum(r["jobs"] for r in rows),
               exact_direct=sum(r["ticket_correct"] for r in direct),
               exact_loaded_chat=sum(r["ticket_correct"] for r in loaded),
               exact_loaded_all=sum(r["exact"] for r in loaded),
               total_loaded_all=sum(r["jobs"] for r in loaded),peak_gib=max(
               r["sampled_peak_bytes"] for r in rows)/2**30,missed_polls=sum(r["missed_polls"] for r in rows),
               swapouts=sum(r["swapouts"] for r in rows),routes=dict(Counter(r["route"] for r in loaded)),
               dispositions=dict(Counter(r["disposition"] for r in loaded)),
               triggers=dict(Counter(r["trigger"] for r in loaded)),
               resumed=sum(r["native_resumed"] for r in loaded),
               observations_complete=eligible and complete,
               latest_background_s=max((r["background_ns"] for r in loaded),default=0)/1e9,
               maximum_overshoot_ms=max(r["overshoot_ns"] for r in rows)/1e6,
               missed_target_arrivals=sum(not r["on_time_service"] for r in loaded),
               paired_p95_established=False)
    if not complete:
        return out
    if profile=="pilot":
        # Boundary probes can defer, but must return all registered tasks.
        check(len(ordinary)==4,"incorrect primary conditions")
        return dict(out,ordinary_delivered_to_a=sum(r["on_time_service"] for r in ordinary),
                    ready_for_matched_pairs=eligible and all(r["on_time_service"] for r in ordinary))
    pairs = [rows[i:i+2] for i in range(0,len(rows),2)]
    check(len(direct)==len(loaded)==len(pairs)==100 and all(
          (pair[0]["mode"]=="alone")==(i%2==0) for i,pair in enumerate(pairs)),"pair imbalance")
    intended = tails(pairs,"intended_ns")
    submitted = tails(pairs,"submit_ns")
    enough = eligible and all(r["on_time_service"] for r in loaded)
    return dict(out,from_intended_arrival=intended,from_submit=submitted,
                overshoot=latency([r["overshoot_ns"] for r in loaded]) if min(r["overshoot_ns"] for r in loaded)>0 else None,
                paired_p95_established=True,target_met=enough and
                    max(intended["ratio"],submitted["ratio"])<=1.10,
                dependent_repeats=True,
                caution="A repeated synthetic question under a single device schedule. "
                        "Partial observations and late arrivals remain in the data.")
