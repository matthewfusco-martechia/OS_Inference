"""Offline policy and evidence adapter for a supervised 16-command falsifier. No launcher."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
REVIEW=HERE.parents[1]/"Review/Research"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def known(path,pin):
    check(path.resolve()==path and sha256(path.read_bytes()).hexdigest()==pin,"source drift")
    return runpy.run_path(str(path))


S=known(HERE/"stage.py","931847453eb79f878ff5c245a7f0671bcfbd69b4a2bfa923d915cbea9907baf7")
E=known(REVIEW/"ProjectWarmEligibility/check.py",
        "b7ff08a137db4e266843b83c931833df7fdd66f4ffe9d9f3a9cf338a07617a64")
VISIBLE=known(REVIEW/"ProjectVisibleCallback/review.py",
              "463d47882bc0fb764679a3dc709d97fced781812e687e13eb0ed075fb0e36901")
L,Warm=E["L"],E["Warm"]
ARMS=("control","notify")
PEAKS=("sampled_peak_bytes","lifetime_rss_bytes","lifetime_footprint_bytes","peak_mlx_bytes")
QUANTUM=50_000
LIMIT=2_000_000


def windows(event,arm,traces):
    """Check every opportunity against the actual authoritative receipt and the next real callback."""
    check(arm in ARMS and type(traces) is list,"unknown policy")
    none=dict(opportunities=0,window_ns=0,requested_wait_ns=0,window_overshoot_ns=0,
              pickup="ordinary",notified_at_target=False)
    if event["mode"]=="alone" or arm=="control":
        check(traces==([] if event["mode"]=="alone" else [[],[]]),"ordinary wait")
        return none
    check(event["mode"]=="decode" and len(traces)==2 and traces[1]==[] and
          type(traces[0]) is list and 0<len(traces[0])<=40,"window inventory")
    agent=event["agent_a"]
    requested=agent["requested_ordinal"]
    eligible=requested if requested is not None else len(agent["ids"])-1
    check(type(eligible) is int and 0<eligible<len(agent["ids"]),"incorrect count")
    left=LIMIT
    elapsed=asked=over=0
    pickup="ordinary"
    entries=traces[0]
    for n,t in enumerate(entries,1):
        check(n<=eligible and left>0 and type(t) is dict and
              set(t)=={"ordinal","start_ns","end_ns","allowance","signal_ns","notified","queued"} and
              all(type(t[k]) is int for k in ("ordinal","start_ns","end_ns","allowance")) and
              t["ordinal"]==n and type(t["notified"]) is type(t["queued"]) is bool,"window metadata")
        start,end,wake=t["start_ns"],t["end_ns"],t["signal_ns"]
        next_event=agent["requested_ns"] if requested==n else agent["token_times_ns"][n]
        check(agent["callback_times_ns"][n-1]<=start<=end<=next_event and t["queued"]==(requested==n),
              "clock or receipt crossover")
        if n==event["value"]:
            check(event["signal_ns"]<=start,"wait before sender signal")
        ask=t["allowance"]
        if ask==0:
            check(start==end and not t["notified"] and wake is None and t["queued"] and
                  event["received_ns"]<=start,"false instant pickup")
            pickup="already_queued"
            continue
        check(ask==min(QUANTUM,left) and (t["notified"] or end>=start+ask),"timeout or allowance")
        elapsed+=end-start
        asked+=ask
        over+=max(0,end-start-ask)
        left=max(0,left-max(ask,end-start))
        if t["queued"]:
            check(type(wake) is int and start<=event["received_ns"]<=wake<=min(end,event["reply_ns"]),
                  "unmatched notification")
            pickup="notified" if t["notified"] and wake<=start+ask else "late"
        else:
            check(wake is None and not t["notified"] and event["received_ns"]>=end,
                  "missed occupied window")
    check(len(entries)==eligible or left==0,"unaccounted opportunity")
    hit=(pickup=="notified" and requested==event["value"] and event["route"]=="agent_a")
    return dict(opportunities=len(entries),window_ns=elapsed,requested_wait_ns=asked,
                window_overshoot_ns=over,pickup=pickup,notified_at_target=hit)


def comparison(rows):
    grouped={(a,m):[r for r in rows if (r["arm"],r["mode"])==(a,m)]
             for a in ARMS for m in ("alone","decode")}
    check(all(len(x)==4 for x in grouped.values()),"missing arm")
    ref,new=(grouped[a,"decode"] for a in ARMS)
    wins=[]
    for i,(a,b) in enumerate(zip(ref,new,strict=True)):
        if (b["notified_at_target"] and a["detected"] is not None and a["detected"]>b["value"]
                and all(b[key]<a[key] for key in ("queue_ns","submit_ns","intended_ns"))):
            wins.append(i)
    progress=all(100*b[k]<=103*a[k] for a,b in zip(ref,new,strict=True)
                 for k in ("agent_a_ns","agent_b_ns","background_ns","finish_ns","service_ns"))
    elapsed_within=all(x["window_ns"]<=LIMIT for x in new)
    requests_within=all(0<=x["requested_wait_ns"]<=LIMIT for x in new)
    saved={k:sum(a[k]-b[k] for a,b in zip(ref,new,strict=True))/4
           for k in ("submit_ns","intended_ns","queue_ns")}
    def peak(arm,mode,key):
        return max(row[key] for row in grouped[arm,mode])
    increases={mode:{k:peak("notify",mode,k)-peak("control",mode,k) for k in PEAKS}
               for mode in ("alone","decode")}
    cold,solo=(grouped[a,"alone"] for a in ARMS)
    idle_ok=all(100*sum(x[k] for x in solo)<=101*sum(x[k] for x in cold)
                for k in ("submit_ns","finish_ns","service_ns"))
    complete_progress=all(r["on_time_service"] and r["native_resumed"] for r in ref+new)
    safe=all(v<=0 for g in increases.values() for v in g.values())
    passed=(progress and elapsed_within and requests_within and idle_ok and complete_progress and safe and
            len(wins)>=3 and {new[i]["value"] for i in wins}=={8,16} and {i<2 for i in wins}=={False,True}
            and min(saved.values())>=20_000_000 and max(b["queue_ns"] for b in new)<=20_000_000)
    return dict(win_blocks=wins,mean_saving=saved,peak_changes_bytes=increases,progress_ok=progress,
                ordinary_service=complete_progress,solo_ok=idle_ok,elapsed_within_budget=elapsed_within,
                all_within_request_cap=requests_within,
                measured_screen_gate=passed,notification_hits=sum(r["notified_at_target"] for r in new))


class Tail:
    name="chat-tail-control"
    source=S["STAGED"]
    revision="f8b693c"
    repo="requires-explicit-operator-slot"
    profiles=("screen",)
    marker=b"PROJECT_CHAT_TAIL "
    purpose="One subscribed sender, bounded opportunity after delivery. No scored tail or promotion."

    @staticmethod
    def files():
        return dict(warm=Warm.files(),**{fn:sha256((HERE/fn).read_bytes()).hexdigest()
                                        for fn in ("policy.py","stage.py","Offer.swift.in","audit.py")})

    @staticmethod
    def options(arm):
        check(arm in ARMS,"unknown arm")
        return dict(Warm.options("one"),OS_CHAT_TAIL=arm)

    @staticmethod
    def schedule(n,profile):
        check(n==32704 and profile=="screen","only the 32K screen")
        jobs,arms=[],[]
        for block,k in enumerate((8,16,16,8)):
            modes=(("alone",0),("decode",k))
            for mode,value in (modes if block%2==0 else modes[::-1]):
                for arm in (ARMS if block<2 else ARMS[::-1]):
                    jobs.append(["interactive",f"tail-32704-{len(jobs):02}",mode,str(value)])
                    arms.append(arm)
        return jobs,arms

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        data=deepcopy(marker)
        check(event["n"]==p["n"]==32704 and arm in ARMS and data.pop("variant",None)==arm and
              type(data["decoders"]) is list and
              sha256(VISIBLE["canonical"](p["controls"])).hexdigest()==VISIBLE["CONTROLS"][32704],
              "variant or identities")
        traces=[d.pop("offers") for d in data["decoders"]]
        r=Warm.verify(ctx,p,event,data,command,"one",ack)
        for i,k in enumerate(VISIBLE["SLOTS"]):
            if event[k] is not None:
                VISIBLE["first_digit"](event[k],i,p["controls"][i],False)
        VISIBLE["chat_clocks"](event["chat"],event,r,False)
        extra=windows(event,arm,traces)
        a,b=event["agent_a"],event["agent_b"]
        return dict(r,**extra,detected=a["requested_ordinal"] if a else None,
                    agent_a_ns=a["return_ns"]-a["enqueued_ns"] if a else None,
                    agent_b_ns=b["return_ns"]-b["begin_ns"] if b else None)

    @staticmethod
    def outcome(rows,p):
        jobs,arms=Tail.schedule(p["n"],p["profile"])
        count=len(rows)
        check(0<count<=16 and [x["command"] for x in rows]==jobs[:count] and
              [x["arm"] for x in rows]==arms[:count] and
              all(x["mode"]==x["command"][2] and x["value"]==int(x["command"][3]) for x in rows),
              "wrong order or count")
        out=L["summary_common"](rows,p["n"],"screen")
        check(out["eligible"] and all(all(0<r[k]<12<<30 for k in PEAKS) for r in rows),"resource gate")
        out.update(complete=count==16,paired_p95_established=False,target_met=None,
                   release_qualified=False,cancellation_exercised=False,measured_screen_gate=False)
        if count==16:
            check(out["matched_active_states"]==32 and out["delivered_ids"]==504 and
                  out["correct_chats"]==16 and out["all_correct"]==24,"changed stop or quality")
            out.update(comparison(rows))
        return out
