"""Scoped replay and locked capture of repeated, independently retired 8K chat turns."""
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
STAGE = runpy.run_path(str(HERE/"stage.py"))
V = STAGE["V"]
L = V["L"]
W = runpy.run_path(str(HERE.parent/"ProjectLiveCheck/check_warm.py"))
check, keys, eq, clock = (W[k] for k in ("demand","keys","exact","timeline"))
ROW, CAP, TAIL, PRIVATE = 46080, 6144, 2560, 512
CEILING = 2560 << 20
ORDINALS = (8,16,16,8)
ARMS = ("cancel","idle","loaded")
CONTROL = HERE.parents[1]/"docs/prefill/project-cycle/evidence/stop-8192"
WINDOW = ("index ordinal start_ns agent_enqueued_ns grant_begin_ns grant_end_ns "
          "denial trigger signal_ns submit_ns reply_ns separate agent ring chat cancellation "
          "work_end_ns live audit_ns stale_release_denied retire_ns retired_ns replay_denied "
          "released checked_ns memory end_ns")
JOB = ("slot prompt_sha256 limit status received_ns begin_ns end_ns gate_ns return_ns ids "
       "token_times_ns admission reused active_tokens allocated_bytes cache_sha256 "
       "callback_times_ns visible_ns")


def fixed(row, **fields):
    eq({k:row[k] for k in fields}, fields, "metadata differs from registration")


def verify_clocks(row, fields, previous, last):
    clock(previous, *(row[k+"_ns"] for k in fields.split()), last)


def memory(sample, prev=None, measured=False):
    keys(sample, "at_ns resident_bytes footprint_bytes peak_resident_bytes peak_footprint_bytes "
                 "active_mlx_bytes peak_mlx_bytes cache_mlx_bytes")
    check(all(type(v) is int and v >= (0 if k=="cache_mlx_bytes" else 1)
              for k,v in sample.items()), "invalid memory sample")
    for kind,field in (("resident","resident"),("footprint","footprint"),("mlx","active_mlx")):
        peak = "peak_"+kind+"_bytes"
        check(sample[peak] >= sample[field+"_bytes"], "peak below current")
        if prev and (kind!="mlx" or measured):
            check(sample[peak]>=prev[peak],"watermark reversal")


def state(gens, refs):
    agents = [i for i in gens if i!=2]
    slots = {str(i):{k:refs[i][k] for k in ("active_tokens","cache_sha256")} for i in gens}
    shared = CAP if agents else 0
    return dict(slots=slots,generations={str(i):v for i,v in gens.items()},
                shared_rows=shared, active_rows=sum(refs[i]["active_tokens"] for i in gens)
                -max(0,len(agents)-1)*CAP,
                allocated_bytes=(shared+TAIL*len(agents)+PRIVATE*(2 in gens))*ROW)


def ledger(slot, prior, idle):
    # A replacement keeps every old tail. Prefix creation and its 2048-row
    # temporary end before the new tail is materialized. A nested child sees
    # the paused reservation even though publication has not happened yet.
    direct = slot==2
    creating = not prior and not idle
    public = CAP*ROW if creating else 0
    candidate = 0 if direct else public
    paused = (TAIL*ROW+public) if direct and not idle else 0
    chunk = 2048*ROW if candidate else 0
    tail = (PRIVATE if direct else TAIL)*ROW
    held = prior+paused
    extra = candidate + max(tail,chunk)
    peak = held+extra
    required = peak + (0 if direct else TAIL*ROW)
    check(required<=CEILING,"over cap")
    return dict(held=held,paused=paused,candidate=candidate,chunk=chunk,tail=tail,
                extra=extra,peak=peak,required=required,reserve=TAIL*ROW,limit=CEILING,
                shared_rows=0 if direct else CAP,page=16384,accepted=1)


def job(row, slot, ref, expected, admission, allocated):
    keys(row,JOB + (W["I"]["AGENT"] if slot!=2 else ""))
    ok = expected=="served"
    ids = ref["ids"] if ok else ref["ids"][:4]
    fixed(row,slot=slot,prompt_sha256=ref["prompt_sha256"],ids=ids,limit=64,status=expected,
          admission=admission,allocated_bytes=allocated if ok else None,
          active_tokens=ref["active_tokens"] if ok else None,cache_sha256=ref["cache_sha256"] if ok else None,
          reused=(CAP if slot!=2 and not admission["candidate"] else 0) if ok else None)
    t, c = row["token_times_ns"],row["callback_times_ns"]
    check(len(t)==len(c)==len(ids), "missing delivery or callback")
    clock(*t,strict=True)
    clock(*c,strict=True)
    if not ok:
        check(row["gate_ns"] is None,"cancelled publication")
    gate = [row["gate_ns"]] if ok else []
    clock(row["received_ns"],row["begin_ns"],*(x for pair in zip(t,c) for x in pair),
          *gate,row["end_ns"],row["return_ns"])
    clock(c[0],row["visible_ns"],c[-1])


def background(w, k, slot):
    a,t,r = w["agent"],w["chat"],w["ring"]
    times, calls = a["token_times_ns"],a["callback_times_ns"]
    deferred = t["status"]=="deferred"
    origin = 0 if a["reused"]==0 else CAP
    expected = [(min(start+2048,8191),layer) for start in range(origin,8191,2048)
                for layer in range(1,40)] + [(8192,40),(8192,0)]
    polls = a["polls"]
    check(type(polls) is list and len(polls)==len(expected),"lost admission or drain poll")
    for p,(rows,layer) in zip(polls,expected):
        keys(p,"rows layer at_ns")
        fixed(p,rows=rows,layer=layer)
    clock(w["agent_enqueued_ns"],w["start_ns"],w["grant_end_ns"],a["received_ns"])
    clock(a["received_ns"],a["begin_ns"],a["opened_ns"],*(p["at_ns"] for p in polls[:-1]),times[0],strict=True)
    clock(calls[0],w["denial"]["start_ns"],w["denial"]["end_ns"],times[1])
    clock(calls[k-1],w["signal_ns"],times[k],a["native_end_ns"],a["gate_ns"],a["return_ns"],w["work_end_ns"])
    d,req = a["drained_ordinal"],a["requested_ordinal"]
    check(type(d) is int and k<=d<=len(times), "drain outside callback range")
    clock(calls[d-1],a["drained_ns"],polls[-1]["at_ns"],a["native_end_ns"])
    clock(calls[-1],a["native_end_ns"])
    if deferred:
        check(a["resume_ns"] is None,"resume without pickup")
        clock(polls[-1]["at_ns"],t["received_ns"],t["end_ns"],w["reply_ns"])
    else:
        eq(t["begin_ns"],polls[-1]["at_ns"],"unrelated pickup")
        clock(t["received_ns"],t["begin_ns"],t["return_ns"],a["resume_ns"],a["native_end_ns"])
    if req is None:
        check(d==len(times) and a["requested_ns"] is None and a["native_resume_ns"] is None,
              "impossible late ticket")
        clock(calls[-2],t["received_ns"])
    else:
        check(not deferred and type(req) is int and req==d<len(times),"invalid depth-one drain")
        clock(calls[d-2],t["received_ns"],a["requested_ns"],a["drained_ns"])
        clock(calls[d-1],a["requested_ns"])
        clock(a["resume_ns"],a["native_resume_ns"],times[d])
    ring = W["decoder"](a,"one")
    eq({key:v for key,v in r.items() if key!="veto"},ring,"feedback accounting")
    name = ("agent_a","agent_b")[slot]
    V["validate_steps"]({name:a,"route":name,"received_ns":t["received_ns"]},ring,r["veto"],"recheck")
    return "resumed" if req is not None else "deferred" if deferred else "terminal"


def audit(e, refs, arm, ack):
    """Only after registration replay. All event clocks use one monotonic origin."""
    check(arm in ARMS,"unknown arm")
    eq(refs,W["references"](CONTROL,8192),"changed natural controls")
    idle = arm=="idle"
    keys(e,"schema n run arm mode owner_denied clock_ns end_ns audited_ns windows preload initial final before after")
    fixed(e,schema=1,n=8192,run="sustained-8192-"+arm,arm=arm,mode="alone" if idle else "decode",owner_denied=True)
    preload, previous = e["preload"],e["before"]
    keys(preload,"start_ns first_ns last_ns end_ns reset_ns prompt_sha256 ids active_tokens cache_sha256 "
                 "reused allocated_bytes retained_bytes")
    fixed(preload,**refs[2],reused=0,allocated_bytes=PRIVATE*ROW,retained_bytes=0)
    memory(previous)
    clock(*(preload[k+"_ns"] for k in ("start","first","last","end","reset")),previous["at_ns"],e["clock_ns"])
    check(type(e["windows"]) is list and len(e["windows"])==4,"missing attempts")
    generations, results, epoch = {},[],0
    eq(e["initial"],state({},refs),"nonempty warm reset")
    end = e["clock_ns"]
    for i,w in enumerate(e["windows"]):
        keys(w,WINDOW)
        k = 0 if idle else ORDINALS[i]
        fault = arm=="cancel" and i==1
        slot = i%2
        if slot==0:
            pair = w["start_ns"]
        fixed(w,index=i,ordinal=k,agent_enqueued_ns=None if idle else pair,trigger="direct" if idle else "token",
              separate=not idle,stale_release_denied=(i>0),replay_denied=True)
        verify_clocks(w,"start grant_begin grant_end submit reply work_end audit retire retired checked",end,w["memory"]["at_ns"])
        clock(w["memory"]["at_ns"],w["end_ns"],e["end_ns"])
        memory(w["memory"],previous,i>0)
        previous,end = w["memory"],w["end_ns"]
        denied = w["denial"]
        keys(denied,"start_ns received_ns finished_ns end_ns status ids begin_ns")
        fixed(denied,begin_ns=None,status="denied",ids=[])
        verify_clocks(denied,"start received finished end",w["grant_end_ns"],w["submit_ns"])
        a,t = w["agent"],w["chat"]
        due = w["submit_ns"] if idle else w["signal_ns"]
        clock(w["grant_end_ns"],due,w["submit_ns"],t["received_ns"],w["reply_ns"])
        prior = state(generations,refs)["allocated_bytes"]
        status = t["status"]
        deferred = status=="deferred"
        if deferred:
            check(not idle and not fault,"required control missing")
            keys(t,"received_ns end_ns status ids")
            eq(t["ids"],[],"deferred delivery")
        else:
            job(t,2,refs[2],"cancelled" if fault else "served",ledger(2,prior,idle),prior+PRIVATE*ROW)
            clock(t["return_ns"],w["work_end_ns"])
            if not fault:
                epoch += 1
                generations[2] = epoch
        if fault:
            cancel = w["cancellation"]
            keys(cancel,"start_ns end_ns after")
            fixed(cancel,after=4)
            clock(t["callback_times_ns"][-1],cancel["start_ns"],t["end_ns"],cancel["end_ns"],t["return_ns"])
        else:
            check(w["cancellation"] is None,"unexpected cancellation")
        if idle:
            check(a is None and w["ring"] is None and w["signal_ns"] is None,"idle interference")
            clock(w["reply_ns"],t["begin_ns"])
            phase = "direct"
        else:
            epoch += 1
            generations[slot] = epoch
            job(a,slot,refs[slot],"served",ledger(slot,prior,False),state(generations,refs)["allocated_bytes"])
            phase = background(w,k,slot)
        eq(w["live"],state(generations,refs),"published state drift")
        generations.pop(2,None)
        post = state(generations,refs)
        eq(w["released"],post,"retirement changed other state")
        req = [j["admission"]["required"] for j in (a,t) if j and "admission" in j]
        report = dict(index=i,phase=phase,status=status,slot=None if idle else slot,ordinal=k,
            start_ns=w["start_ns"],end_ns=end,window_ns=end-w["start_ns"],grant_ns=w["grant_end_ns"]-w["grant_begin_ns"],
            retirement_ns=w["retired_ns"]-w["retire_ns"],audit_release_ns=end-w["work_end_ns"],
            cancellation_ns=cancel["end_ns"]-cancel["start_ns"] if fault else None,
            sender_ns=w["submit_ns"]-due,receipt_ns=t["received_ns"]-w["submit_ns"],
            chat_callbacks=len(t["ids"]),agent_callbacks=0 if idle else len(a["ids"]),
            previous_kv_bytes=prior,peak_required_kv_bytes=max(req),retained_kv_bytes=post["allocated_bytes"],
            resident_bytes=previous["resident_bytes"],footprint_bytes=previous["footprint_bytes"],
            agent_completion_ns=None if idle else a["return_ns"]-pair,terminal_ns=t["end_ns"]-due)
        if not deferred:
            report.update(queue_ns=t["begin_ns"]-w["submit_ns"],private_ns=t["visible_ns"]-t["begin_ns"],
                          pickup_ns=t["begin_ns"]-t["received_ns"],
                          visible_ns=t["visible_ns"]-due,first_callback_ns=t["callback_times_ns"][0]-due,
                          last_callback_ns=t["callback_times_ns"][-1]-due,
                          chat_return_ns=t["return_ns"]-due)
        if not idle:
            report.update(drain_ordinal=a["drained_ordinal"],claim_gap_ns=None if deferred else
                          t["begin_ns"]-a["drained_ns"],processed_before_pause=a["drained_ordinal"]-k,
                          signal_to_drain_ns=a["drained_ns"]-due,
                          resume_delay_ns=None if phase!="resumed" else a["native_resume_ns"]-t["return_ns"],
                          old_agent_tail_bytes=(TAIL*ROW if i>=2 else 0))
        results.append(report)
    eq(e["final"],state(generations,refs),"final branches changed")
    memory(e["after"],previous,True)
    clock(end,e["end_ns"],e["after"]["at_ns"],e["audited_ns"],ack)
    return results


class Sustained:
    name,repo,profiles,marker = "sustained-chat","explicit-staged-native-required",("screen",),None
    source,revision = STAGE["SOURCE"],V["Veto"].revision
    purpose = ("Repeated 8K service on a single warm lane. Four private grants and retirements per process. "
               "Fault preflight, idle, A/B/A/B. Hold late, deferred, incomplete or unsafe runs. No p95 or release claim.")

    @staticmethod
    def files():
        return dict(parent=V["Veto"].files(),dependencies=STAGE["PINS"],
                    overlay={name:V["digest"](V["read"](HERE,name))
                             for name in (*STAGE["PARTS"],"stage.py","study.py")})

    @staticmethod
    def options(arm):
        check(arm in ARMS,"arm")
        return dict(V["Veto"].options("recheck"),OS_PROJECT_SUSTAINED=arm)

    @staticmethod
    def schedule(n,profile):
        check(type(n) is int and n==8192 and profile=="screen","8K sustained screen only")
        return [["interactive","sustained-8192-"+a,"alone" if a=="idle" else "decode",
                 "0" if a=="idle" else "8"] for a in ARMS],list(ARMS)

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        check(marker is None and arm in ARMS and
              command==Sustained.schedule(p["n"],p["profile"])[0][ARMS.index(arm)],"command mismatch")
        check(p["cap_bytes"]==CEILING and p["memory_limit_exclusive"]==12<<30 and
              all(p["scores"][name]["exact"] and p["scores"][name]["visible"]
                  for name in ("agent_a","agent_b","chat_short")),"unqualified controls")
        turns = audit(event,p["controls"],arm,ack)
        served = [x for x in turns if x["status"]=="served"]
        resumed = sum(x["phase"]=="resumed" for x in turns)
        after = event["after"]
        # Console maxima include terminal disposition on any missed ticket.
        # Only complete, served turns enter a matched visible comparison.
        return dict(command=command,mode=event["mode"],windows=turns,route=arm,
                    intended_ns=max(w["visible_ns"] if w["status"]=="served" else w["terminal_ns"] for w in turns),
                    queue_ns=max(w.get("queue_ns",w["terminal_ns"]-w["sender_ns"]) for w in turns),
                    native_resumed=(resumed==4),resumes=resumed,completed_chats=len(served),
                    completed_agents=0 if arm=="idle" else 4,
                    callbacks=sum(x["chat_callbacks"]+x["agent_callbacks"] for x in turns),
                    service_ns=event["end_ns"]-event["clock_ns"],
                    peak_required_kv_bytes=max(x["peak_required_kv_bytes"] for x in turns),
                    lifetime_rss_bytes=after["peak_resident_bytes"],lifetime_footprint_bytes=after["peak_footprint_bytes"],
                    peak_mlx_bytes=after["peak_mlx_bytes"])

    @staticmethod
    def outcome(rows,p):
        commands,arms = Sustained.schedule(p["n"],p["profile"])
        check(0<len(rows)<=3 and [r["arm"] for r in rows]==arms[:len(rows)]
              and [r["command"] for r in rows]==commands[:len(rows)],"unmatched window")
        complete = len(rows)==3
        eligible = complete
        for row in rows:
            expected = 3 if row["arm"]=="cancel" else 4
            safe = row["completed_chats"]==expected and (row["arm"]=="idle" or row["native_resumed"])
            safe &= (row["missed_polls"]==row["swapouts"]==0 and row["sampled_below_12_gib"] and
                     max(row[key] for key in V["PEAKS"])<12<<30)
            eligible = eligible and safe
        summary = dict(complete=complete,functional_screen=eligible,release_qualified=False,
                       paired_p95_established=False,matched_windows=None)
        if eligible:
            _,idle,loaded = rows
            summary["loaded_service_ns"] = loaded["service_ns"]
            summary["loaded_correct_tasks_per_minute"] = 8*60_000_000_000/loaded["service_ns"]
            summary["final_kv_bytes"] = loaded["windows"][-1]["retained_kv_bytes"]
            summary["matched_windows"] = [
                dict(index=i,ordinal=b["ordinal"],slot=b["slot"],idle_ns=a["visible_ns"],
                     loaded_ns=b["visible_ns"],first_callback_delta_ns=b["first_callback_ns"]-a["first_callback_ns"],
                     completion_delta_ns=b["terminal_ns"]-a["terminal_ns"],
                     within_ten_percent=b["visible_ns"]*10<=a["visible_ns"]*11)
                for i,(a,b) in enumerate(zip(idle["windows"],loaded["windows"],strict=True))]
        return summary


if __name__ == "__main__":
    L["cli"](Sustained)
