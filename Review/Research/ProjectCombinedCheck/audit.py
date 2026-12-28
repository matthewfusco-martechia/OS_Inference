"""Fail closed on output drift, timing anomalies, unauthorized reads or a broken reservation."""
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE/"design.py"))
S, A, B, T, L = (D[k] for k in ("S","A","B","T","L"))
H = S["H"]
check, encode, digest = (S[k] for k in ("check","encode","digest"))
EVENT = S["EVENT"] | set(("share priority trigger eligible sharing service layer_events_ns resume_ns "
                          "deferral contract token_times_ns").split())
DEF = set("start_ns end_ns release_ns released_ns admission callbacks before after retained".split())
CONTRACT = set("start_ns end_ns ids token_times_ns admission before after revoke_ns revoked_ns revoked_calls removals".split())


def slot(name):
    return 0 if name==A else (2 if name in (T,L) else 1)


def ordered(times, description):
    check(all(type(t) is int and t > 0 for t in times) and
          all(a < b for a,b in zip(times,times[1:])), description)


def interruption(events, expected, after):
    a = events[0]
    polls = a["layer_events_ns"]
    resume = a["resume_ns"]
    check(type(polls) is list and len(polls)<=39, "layer event count")
    check((resume is not None) == expected["priority"], "resume state")
    if expected["service"] != "layer":
        check(not polls, "unexpected layer polls")
    if len(events)==1:
        return
    a,b,t = events
    check(a["end_ns"]<=b["start_ns"],"second agent before first agent completion")
    arrived = t["arrival_ns"]
    trigger = expected["trigger"]
    if trigger.startswith("decode-"):
        k = int(trigger.split("-")[1])
        check(len(a["ids"])>k and arrived==a["token_times_ns"][k-1],"decode arrival ordinal")
        if expected["priority"]:
            check(arrived<=t["start_ns"] and t["end_ns"]<=resume<=a["token_times_ns"][k],
                  "unaccounted decode work")
    else:
        ms = 250 if trigger=="contract" else int(trigger.split("-")[1])
        check(arrived==a["clock_ns"]+ms*1_000_000 and a["begin_ns"]<arrived<a["first_ns"],
              "read arrival")
        if expected["priority"]:
            ordered([a["begin_ns"],*polls],"out-of-order polls")
            check(polls and all(x < arrived for x in polls[:-1]) and
                  arrived <= polls[-1]==t["start_ns"] and t["end_ns"]<=resume<a["first_ns"],
                  "missed first eligible layer or failed resumption")
    if not expected["priority"]:
        check(b["end_ns"]<=t["start_ns"],"FIFO inversion")
    if after:
        check(a["end_ns"] <= after["start_ns"] < after["end_ns"] <= b["start_ns"],
              "transaction outside agent boundary")


def snapshots(events, expected, rejected, snapshots, elapsed):
    a = events[0]
    d,c = a["deferral"],a["contract"]
    check((d is not None)==(rejected is not None) and
          (c is not None)==(expected["trigger"]=="contract"),"unexpected deferral or cancellation")
    check(not (c and d),"unsupported transaction")
    prior = {k:v for k,v in snapshots.items() if k=="0" or (k=="2" and expected["priority"])}
    end = a["done_ns"]+a["final_audit_ns"]
    if rejected:
        check(type(d) is dict and set(d)==DEF,"missing deferral evidence")
        remaining = {k:v for k,v in prior.items() if k!="0"}
        check(encode(d["admission"])==encode(rejected) and type(d["callbacks"]) is int and
              d["callbacks"]==0 and encode(d["before"])==encode(d["after"])==encode(prior) and
              encode(d["retained"])==encode(remaining), "publication during denial or wrong release")
        ordered([d[x+"_ns"] for x in ("start","end","release","released")]+[events[1]["start_ns"]],
                "retirement order")
        snapshots.pop("0")
    if c is not None:
        check(type(c) is dict and set(c)==CONTRACT, "incomplete transaction proof")
        b = events[1]
        check(encode(c["before"])==encode(c["after"])==encode(prior) and
              encode(c["ids"])==encode(b["ids"][:4]) and len(c["ids"])==4 and
              encode(c["admission"])==encode(b["admission"]), "cancel mutated history or retry diverged")
        check(type(c["removals"]) is type(c["revoked_calls"]) is int and
              c["removals"]==1 and c["revoked_calls"]==3, "revocation coverage")
        check(type(c["token_times_ns"]) is list and len(c["token_times_ns"])==4,"cancel times")
        ordered([c["start_ns"],*c["token_times_ns"],c["end_ns"],b["start_ns"],b["end_ns"]],"retry order")
        ordered([end,c["revoke_ns"],c["revoked_ns"],elapsed],"revocation timing")
        end = c["revoked_ns"]
    check(end<=elapsed,"audit after exit")
    return end


def compare_answer(r,score,name,solo,forced,refs,owners):
    """All combined events are checked against an independent empty reader in this build."""
    ids,h = r["ids"],r["cache_sha256"]
    key = (name,forced)
    identity = (name,r["active_tokens"],tuple(ids))
    check(H["receipt"](h) and owners.setdefault(h,identity)==identity,"cache alias or token drift")
    if not forced:
        prior,old_score = refs[name,True]
        check(ids==S["stopped"](prior["ids"]) and score==old_score,"stop or answer drift")
        if len(ids)==64:
            check(h==prior["cache_sha256"],"full natural cache")
    if solo and key not in refs:
        refs[key] = r,score
        return
    prior,old_score = refs[key]
    check(ids==prior["ids"] and score==old_score and h==prior["cache_sha256"],
          f"{name} differs from its independent control")


def service(ctx,plan,command,events,elapsed,refs,owners,data):
    classic,tok = ctx[0]["classic"],ctx[1]
    fields = classic["fields"]
    n = plan["n"]
    route,label,policy,share,priority,trigger,*names = command
    expected = D["mode"](command)
    ledger,rejected = D["account"](data,command)
    solo,forced = trigger=="alone",policy==D["FOR"]
    check(type(events) is list and len(events)==len(names) and
          all(type(r) is dict and set(r)==EVENT for r in events),"event fields")
    a = events[0]
    clock,final_audit = a["clock_ns"],a["final_audit_ns"]
    check(type(clock) is type(final_audit) is int and 0<clock==a["start_ns"] and final_audit>0,
          "first call or final audit time")
    check(a["resume_ns"] is None or type(a["resume_ns"]) is int,"resume clock")
    receipt = {k:a[k] for k in ("layer_events_ns","resume_ns","deferral","contract")}
    calls,final = {},{}
    for j,(r,name) in enumerate(zip(events,names,strict=True)):
        c,s = data[name],slot(name)
        q,allocated = ledger[name]
        ids = r["ids"]
        score = S["answer"](ctx,c,ids,forced)
        active = c["length"]+len(ids)-1
        reused = q["shared_rows"] if s==1 else 0
        fields(r,"joint service",schema=1,route=route,run=label,size=n,sequence=j,case=name,slot=s,
               length=c["length"],prompt_sha256=c["sha256"],forced=forced,reuse_enabled=q["shared_rows"]>0,
               reused=reused,active_tokens=active,allocated_bytes=allocated,admission=q,owner_denied=True,
               boundary_rows=0,clock_ns=clock,final_audit_ns=final_audit,**expected,**receipt)
        if solo or s!=2:
            fields(r,"arrival",arrival_ns=clock)
        ts = r["token_times_ns"]
        check(type(ts) is list and len(ts)==len(ids) and ts[0]==r["first_ns"] and ts[-1]==r["last_ns"],
              "loss or replay")
        ordered(ts,"non-monotone token clocks")
        compare_answer(r,score,name,solo,forced,refs,owners)
        times = S["timing"](r,score,elapsed)
        if r["visible_ns"] is not None and r["visible_ns"]>r["last_ns"]:
            check(not classic["verify"]["score"](tok,ids[:-1],c)["visible"],"late visible event")
        final[str(s)] = dict(active_tokens=active,cache_sha256=r["cache_sha256"])
        calls[name] = dict(**times,emitted=len(ids),reused=reused,processed=c["length"]-reused,
                           score=score,active_bytes=active*D["ROW"],required=q["required"])
    interruption(events,expected,a["deferral"] or a["contract"])
    agents = [r for r in events if slot(r["case"])!=2]
    agents_last = max((r["last_ns"] for r in agents),default=None)
    agents_end = max((r["end_ns"] for r in agents),default=None)
    done = max(r["end_ns"] for r in events)
    finish = max(r["last_ns"] for r in events)
    end = snapshots(events,expected,rejected,final,elapsed)
    peak = 0
    for r in sorted(events,key=lambda x:x["end_ns"]):
        fields(r,"final proof",final=final,agents_last_ns=agents_last,agents_end_ns=agents_end,done_ns=done)
        x = r["peak_mlx_bytes"]
        check(type(x) is int and 0 < x <= 48<<30 and x >= peak,"MLX lifetime peak")
        peak = x
    ticket = calls.get(T) or calls.get(L)
    return dict(loaded=not solo,contract=trigger=="contract",trigger=trigger,forced=forced,
                switches=share+priority,b=None if solo else names[1],chat=names[-1] if ticket else None,
                deferred=bool(rejected),required=max(x["required"] for x in calls.values()),
                retained=max(events,key=lambda x:x["end_ns"])["allocated_bytes"],
                processed=sum(x["processed"] for x in calls.values()),
                emitted=sum(x["emitted"] for x in calls.values()),
                count=len(calls), exact=sum(x["score"]["exact"] for x in calls.values()),
                ticket_ok=ticket is None or ticket["score"]["exact"],
                ticket_ns=ticket["visible_ns"] if ticket else None,
                agents_end_ns=agents_end-clock if agents else None,
                agent_first_ns=agents[0]["first_ns"]-clock if agents else None,
                all_visible=all(x["visible_ns"] is not None for x in calls.values()),
                finish_ns=finish-clock,done_ns=done-clock,final_audit_ns=final_audit,
                peak_mlx_bytes=peak,tasks=calls),end


def process(ctx,plan,pin,i,r,prior,seen,refs,owners,data):
    classic = ctx[0]["classic"]
    keys = {"pin","index","trace","events","started_ns","ended_ns","elapsed_ns","swap_before","swap_after",
            "ack_ns"}
    check(type(r) is dict and set(r)==keys and set(r["trace"])==H["TRACE"],"process fields")
    classic["fields"](r,"plan",pin=pin,index=i)
    start,end,elapsed = (r[k] for k in ("started_ns","ended_ns","elapsed_ns"))
    check(type(start) is type(end) is type(elapsed) is int and prior<start<end and
          0<elapsed<=640_000_000_000,"lasting or overlapping processes")
    a,b,trace = r["swap_before"],r["swap_after"],r["trace"]
    check(type(a) is type(b) is int and a==b and a>=0,"swap activity")
    classic["fields"](trace,"power or clocks",power_start="AC Power",power_end="AC Power",
                      elapsed_s=elapsed*1e-9,wall_s=(end-start)*1e-9,swapouts=0)
    cmd = plan["commands"][i]
    info,last = service(ctx,plan,cmd,r["events"],elapsed,refs,owners,data)
    check(type(r["ack_ns"]) is int and last<=r["ack_ns"]<elapsed,"completion acknowledgement")
    proc = classic["process"](trace,cmd,plan["binary_sha256"],last*1e-9)
    samples = digest(encode(trace["samples"]))
    check(proc["samples"] and samples not in seen,"empty or duplicate sample array")
    check(max(s["seconds"] for s in trace["samples"])<=r["ack_ns"]*1e-9+1e-6,"poll after release")
    seen.add(samples)
    return dict(proc,**info,peak_swapped_or_compressed_bytes=max(
        s["rows"]["TOTAL"]["swapped_or_compressed_bytes"] for s in trace["samples"]))


def analyze(ctx,plan,pin,rows):
    check(0<len(rows)<=len(plan["commands"]),"process count")
    seen, refs, owners, prior = set(), {}, {}, 0
    data = D["inputs"](ctx,plan["n"])
    items = []
    for i,r in enumerate(rows):
        items.append(process(ctx,plan,pin,i,r,prior,seen,refs,owners,data))
        prior = r["ended_ns"]
    complete = len(items)==len(plan["commands"])
    return dict(pin=pin,profile=plan["profile"],n=plan["n"],complete=complete,verified=len(items),
                predictions=sum(x["emitted"] for x in items),cache_audits=sum(x["count"] for x in items),
                matched_predictions=sum(x["emitted"] for x in items if x["loaded"]),
                matched_active_caches=sum(x["count"] for x in items if x["loaded"]),
                summary=D["summarize"](items,plan["profile"]) if complete else {},runs=items)
