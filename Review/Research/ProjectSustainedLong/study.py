"""One isolated 32K G64 repetition of the sustained controls. Only "run" can launch a child."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


def load(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed dependency "+path.name)
    return runpy.run_path(str(path))


S = load(HERE/"stage.py","510db3995d590180b223a6fac58a3a9ccb0e70258d90911c3ab286493a2c1046")
P = load(S["PARENT"]/"study.py",S["FROZEN"]["study.py"])
VISIBLE = "463d47882bc0fb764679a3dc709d97fced781812e687e13eb0ed075fb0e36901"
VIS = load(HERE.parent/"ProjectVisibleCallback/review.py",VISIBLE)
L,W,V,check,keys,eq,clock,fixed,memory,verify_clocks = (
    P[k] for k in ("L","W","V","check","keys","eq","clock","fixed","memory","verify_clocks"))
encode,digest,read = (L[k] for k in ("encode","digest","read"))
PIN8 = "7c76a181ae365c0ccdaf3c77421ed24846ca2c954f5ee3e6636d303766603e87"
STAMP8 = "5671f7e9da8e0487b6b5370178d2e0d49d18b2b1a785afcc038b044d04331dc8"
CONTROL = HERE.parents[1]/"docs/prefill/project-cycle/evidence/stop-32704"
REF = W["references"](CONTROL,32704)
ROLES = ("agent_a","agent_b","chat_short")
ORDINALS = (8,16,16,8)
ARMS = ("cancel","idle","loaded")
N, WIDTH, CAP, PUBLIC, TAIL, CHAT, ROW = 32704,2044,30660,30720,2560,512,46080
BUDGET, LIMIT = 2560<<20,12<<30


def controls(plan):
    fixed(plan, n=N, profile="screen", cap_bytes=BUDGET, memory_limit_exclusive=LIMIT,
          controls=REF, max_predictions=64, stops=[151643,151645])
    scores = plan["scores"]
    eq([scores[k]["exact"] for k in ROLES],[False,True,True],"control quality changed")
    for slot,key in enumerate(ROLES):
        s = scores[key]
        check(s["stopped"] is True and s["visible"] is True and not s["foreign_anywhere"] and
              len(REF[slot]["ids"])==(21,28,7)[slot] and
              REF[slot]["active_tokens"]==(32724,32731,166)[slot],"unexpected stop or scope")


def state(gens):
    agents = sum(i in gens for i in (0,1))
    slots = {str(i):{k:REF[i][k] for k in ("active_tokens","cache_sha256")} for i in gens}
    return dict(slots=slots,generations={str(i):v for i,v in gens.items()},
                shared_rows=CAP if agents else 0,
                active_rows=sum(REF[i]["active_tokens"] for i in gens)-max(0,agents-1)*CAP,
                allocated_bytes=((PUBLIC if agents else 0)+TAIL*agents+CHAT*(2 in gens))*ROW)


def ledger(slot,prior,idle):
    # Matching uses 30,660 rows. Public storage is pitched at 30,720.
    check(type(slot) is int and slot in (0,1,2) and type(prior) is int and prior>=0 and
          type(idle) is bool and (not idle or (prior==0 and slot==2)), "invalid held state")
    direct = slot==2
    public = PUBLIC*ROW if not prior and not idle else 0
    candidate = 0 if direct else public
    paused = TAIL*ROW+public if direct and not idle else 0
    chunk = 2048*ROW if candidate else 0
    held = prior+paused
    tail = (CHAT if direct else TAIL)*ROW
    peak = held+candidate+max(tail,chunk)
    required = peak + (0 if direct else 2560*ROW)
    check(required<=BUDGET,"over KV ceiling")
    return dict(held=held,paused=paused,candidate=candidate,chunk=chunk,tail=tail,
                extra=peak-held,peak=peak,required=required,reserve=2560*ROW,limit=BUDGET,
                shared_rows=0 if direct else CAP,page=16384,accepted=1)


def job(row,slot,admission,allocated,cancel=False):
    keys(row,P["JOB"]+(W["I"]["AGENT"] if slot!=2 else ""))
    ref = REF[slot]
    VIS["first_digit"](row,slot,ref,cancel)
    fixed(row,limit=64,admission=admission,
          allocated_bytes=None if cancel else allocated,
          active_tokens=None if cancel else ref["active_tokens"],
          cache_sha256=None if cancel else ref["cache_sha256"],
          reused=None if cancel else (CAP if slot!=2 and not admission["candidate"] else 0))
    if cancel:
        check(row["gate_ns"] is None,"cancelled publication")
    gate = [] if cancel else [row["gate_ns"]]
    clock(row["received_ns"],row["begin_ns"],row["callback_times_ns"][-1],
          *gate,row["end_ns"],row["return_ns"])


def polls(created):
    origin = 0 if created else CAP
    return [(min(start+WIDTH,N-1),layer) for start in range(origin,N-1,WIDTH)
            for layer in range(1,40)] + [(N,40),(N,0)]


def background(w,k,slot):
    a,t,r = w["agent"],w["chat"],w["ring"]
    times,calls = a["token_times_ns"],a["callback_times_ns"]
    deferred = t["status"]=="deferred"
    points = a["polls"]
    expected = polls(a["reused"]==0)
    check(type(points) is list and len(points)==len(expected),"incomplete prompt")
    for p,(rows,layer) in zip(points,expected,strict=True):
        keys(p,"rows layer at_ns")
        fixed(p,rows=rows,layer=layer)
    clock(w["agent_enqueued_ns"],w["start_ns"],w["grant_end_ns"],a["received_ns"])
    clock(a["received_ns"],a["begin_ns"],a["opened_ns"],*(p["at_ns"] for p in points[:-1]),times[0],strict=True)
    clock(calls[0],w["denial"]["start_ns"],w["denial"]["end_ns"],times[1])
    clock(calls[k-1],w["signal_ns"],times[k],a["native_end_ns"],a["gate_ns"],a["return_ns"],w["work_end_ns"])
    d,req = a["drained_ordinal"],a["requested_ordinal"]
    check(type(d) is int and k<=d<=len(times),"unaccounted drain")
    clock(calls[d-1],a["drained_ns"],points[-1]["at_ns"],a["native_end_ns"])
    clock(calls[-1],a["native_end_ns"])
    if deferred:
        check(a["resume_ns"] is None,"spurious resume")
        clock(points[-1]["at_ns"],t["received_ns"],t["end_ns"],w["reply_ns"])
    else:
        eq(t["begin_ns"],points[-1]["at_ns"],"wrong pickup")
        clock(t["received_ns"],t["begin_ns"],t["return_ns"],a["resume_ns"],a["native_end_ns"])
    if req is None:
        check(d==len(times) and a["requested_ns"] is None and a["native_resume_ns"] is None,
              "wrong terminal disposition")
        clock(calls[-2],t["received_ns"])
    else:
        check(not deferred and type(req) is int and req==d<len(times),"invalid depth-one drain")
        clock(calls[d-2],t["received_ns"],a["requested_ns"],a["drained_ns"])
        clock(calls[d-1],a["requested_ns"])
        clock(a["resume_ns"],a["native_resume_ns"],times[d])
    decoder = W["decoder"](a,"one")
    eq({key:v for key,v in r.items() if key!="veto"},decoder,"ring accounting")
    name = ROLES[slot]
    V["validate_steps"]({name:a,"route":name,"received_ns":t["received_ns"]},decoder,r["veto"],"recheck")
    if req is None:
        return "deferred" if deferred else "terminal"
    return "resumed" if d < len(times)-1 else "stop_only"


def audit(e,arm,ack):
    idle = arm=="idle"
    keys(e,"schema n run arm mode owner_denied clock_ns end_ns audited_ns windows preload initial final before after")
    fixed(e,schema=1,n=N,run="sustained-32704-"+arm,arm=arm,mode="alone" if idle else "decode",owner_denied=True)
    pre,prev = e["preload"],e["before"]
    keys(pre,"start_ns first_ns last_ns end_ns reset_ns prompt_sha256 ids active_tokens cache_sha256 "
             "reused allocated_bytes retained_bytes")
    fixed(pre,**REF[2],reused=0,allocated_bytes=CHAT*ROW,retained_bytes=0)
    memory(prev)
    clock(*(pre[k+"_ns"] for k in ("start","first","last","end","reset")),prev["at_ns"],e["clock_ns"])
    check(type(e["windows"]) is list and len(e["windows"])==4,"missing attempts")
    gens,results,epoch = {},[],0
    eq(e["initial"],state({}),"warm state reused")
    end = e["clock_ns"]
    for i,w in enumerate(e["windows"]):
        keys(w,P["WINDOW"])
        k = 0 if idle else ORDINALS[i]
        fault = arm=="cancel" and i==1
        slot = i%2
        if slot==0:
            pair = w["start_ns"]
        fixed(w,index=i,ordinal=k,agent_enqueued_ns=None if idle else pair,trigger="direct" if idle else "token",
              separate=not idle,stale_release_denied=i>0,replay_denied=True)
        verify_clocks(w,"start grant_begin grant_end submit reply work_end audit retire retired checked",end,w["memory"]["at_ns"])
        clock(w["memory"]["at_ns"],w["end_ns"],e["end_ns"])
        memory(w["memory"],prev,i>0)
        prev,end = w["memory"],w["end_ns"]
        denial = w["denial"]
        keys(denial,"start_ns received_ns finished_ns end_ns status ids begin_ns")
        fixed(denial,begin_ns=None,status="denied",ids=[])
        verify_clocks(denial,"start received finished end",w["grant_end_ns"],w["submit_ns"])
        a,t = w["agent"],w["chat"]
        due = w["submit_ns"] if idle else w["signal_ns"]
        clock(w["grant_end_ns"],due,w["submit_ns"],t["received_ns"],w["reply_ns"])
        prior = state(gens)["allocated_bytes"]
        status = t["status"]
        if status=="deferred":
            check(not idle and not fault,"required control missing")
            keys(t,"received_ns end_ns status ids")
            eq(t["ids"],[],"deferred delivery")
        else:
            job(t,2,ledger(2,prior,idle),prior+CHAT*ROW,fault)
            clock(t["return_ns"],w["work_end_ns"])
            if not fault:
                epoch += 1
                gens[2] = epoch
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
            gens[slot] = epoch
            job(a,slot,ledger(slot,prior,False),state(gens)["allocated_bytes"])
            phase = background(w,k,slot)
        eq(w["live"],state(gens),"wrong committed branch")
        gens.pop(2,None)
        post = state(gens)
        eq(w["released"],post,"retirement changed owner")
        report = dict(index=i,phase=phase,status=status,slot=None if idle else slot,ordinal=k,
            start_ns=w["start_ns"],end_ns=end,window_ns=end-w["start_ns"],grant_ns=w["grant_end_ns"]-w["grant_begin_ns"],
            retirement_ns=w["retired_ns"]-w["retire_ns"],audit_release_ns=end-w["work_end_ns"],
            cancellation_ns=cancel["end_ns"]-cancel["start_ns"] if fault else None,
            sender_ns=w["submit_ns"]-due,receipt_ns=t["received_ns"]-w["submit_ns"],
            chat_callbacks=len(t["ids"]),agent_callbacks=0 if idle else len(a["ids"]),
            previous_kv_bytes=prior,peak_required_kv_bytes=max(
                j["admission"]["required"] for j in (a,t) if j and "admission" in j),
            retained_kv_bytes=post["allocated_bytes"],
            resident_bytes=prev["resident_bytes"],footprint_bytes=prev["footprint_bytes"],
            agent_completion_ns=None if idle else a["return_ns"]-pair,terminal_ns=t["end_ns"]-due)
        if status!="deferred":
            report.update(queue_ns=t["begin_ns"]-w["submit_ns"],private_ns=t["visible_ns"]-t["begin_ns"],
                          pickup_ns=t["begin_ns"]-t["received_ns"],visible_ns=t["visible_ns"]-due,
                          first_callback_ns=t["callback_times_ns"][0]-due,last_callback_ns=t["callback_times_ns"][-1]-due,
                          chat_return_ns=t["return_ns"]-due)
        if not idle:
            report.update(drain_ordinal=a["drained_ordinal"],claim_gap_ns=None if status=="deferred" else
                          t["begin_ns"]-a["drained_ns"],processed_before_pause=a["drained_ordinal"]-k,
                          signal_to_drain_ns=a["drained_ns"]-due,
                          resume_delay_ns=None if phase not in ("resumed","stop_only") else a["native_resume_ns"]-t["return_ns"],
                          old_agent_tail_bytes=TAIL*ROW if i>=2 else 0)
        results.append(report)
    eq(e["final"],state(gens),"final branches changed")
    memory(e["after"],prev,True)
    clock(end,e["end_ns"],e["after"]["at_ns"],e["audited_ns"],ack)
    return results


class SustainedLong:
    name,repo,profiles,marker = "sustained-long","explicit-staged-native-required",("screen",),None
    source,revision = S["SOURCE"],V["Veto"].revision
    purpose = ("Repeated natural 32K G64 in one reader per arm. Preserve the known A control miss. "
               "Charge all windows and both histories. No p95 or release verdict.")

    @staticmethod
    def files():
        return dict(parent=P["Sustained"].files(),visibility=VISIBLE,
                    overlay={k:digest(read(HERE,k)) for k in ("stage.py","study.py")})

    options = staticmethod(P["Sustained"].options)

    @staticmethod
    def schedule(n,profile):
        check(type(n) is int and n==N and profile=="screen","32K sustained only")
        return [["interactive","sustained-32704-"+a,"alone" if a=="idle" else "decode",
                 "0" if a=="idle" else "8"] for a in ARMS],list(ARMS)

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        check(marker is None and arm in ARMS and
              command==SustainedLong.schedule(p["n"],p["profile"])[0][ARMS.index(arm)],"wrong command")
        controls(p)
        turns = audit(event,arm,ack)
        idle = arm=="idle"
        after = event["after"]
        resumed = sum(x["phase"] in ("resumed","stop_only") for x in turns)
        nonterminal = sum(x["phase"]=="resumed" for x in turns)
        served = sum(x["status"]=="served" for x in turns)
        agents = 0 if idle else 4
        wrong = [i for i,x in enumerate(turns) if not idle and not p["scores"][ROLES[x["slot"]]]["exact"]]
        return dict(command=command,mode=event["mode"],windows=turns,route=arm,
            intended_ns=max(w["visible_ns"] if w["status"]=="served" else w["terminal_ns"] for w in turns),
            queue_ns=max(w.get("queue_ns",w["terminal_ns"]-w["sender_ns"]) for w in turns),
            native_resumed=resumed==4,resumes=resumed,nonterminal_resumes=nonterminal,
            attempted=4+agents,completed_chats=served,completed_agents=agents,
            committed=agents+served,wrong_agent_indices=wrong,correct=agents-len(wrong)+served,
            cancelled=sum(x["status"]=="cancelled" for x in turns),
            deferred=sum(x["status"]=="deferred" for x in turns),
            callbacks=sum(x["chat_callbacks"]+x["agent_callbacks"] for x in turns),
            service_ns=event["end_ns"]-event["clock_ns"],
            peak_required_kv_bytes=max(x["peak_required_kv_bytes"] for x in turns),
            lifetime_rss_bytes=after["peak_resident_bytes"],lifetime_footprint_bytes=after["peak_footprint_bytes"],
            preload_peak_mlx_bytes=event["before"]["peak_mlx_bytes"],peak_mlx_bytes=after["peak_mlx_bytes"])

    @staticmethod
    def outcome(rows,p):
        commands,arms = SustainedLong.schedule(p["n"],p["profile"])
        check(0<len(rows)<=3 and [r["arm"] for r in rows]==arms[:len(rows)] and
              [r["command"] for r in rows]==commands[:len(rows)],"wrong arm order")
        complete = len(rows)==3
        resources = all(r["missed_polls"]==r["swapouts"]==0 and r["sampled_below_12_gib"] and
                        max(r[k] for k in (*V["PEAKS"],"preload_peak_mlx_bytes"))<LIMIT for r in rows)
        consistent = all(r["completed_chats"]==(3 if r["arm"]=="cancel" else 4) and
                         r["cancelled"]==(1 if r["arm"]=="cancel" else 0) and not r["deferred"] and
                         (r["arm"]=="idle" or r["nonterminal_resumes"]==4) for r in rows)
        protocol = complete and resources and consistent
        correct = sum(r["correct"] for r in rows)
        committed = sum(r["committed"] for r in rows)
        attempts = sum(r["attempted"] for r in rows)
        all_correct = complete and all(p["scores"][k]["exact"] for k in ROLES) and correct==committed
        result = dict(n=N,profile="screen",complete=complete,protocol_screen=protocol,
                      prefix_safe=resources and consistent,resource_checks=resources,
                      matched_expected_callbacks=sum(r["callbacks"] for r in rows),
                      correct_chats=sum(r["completed_chats"] for r in rows),
                      correct_agents=sum(r["completed_agents"]-len(r["wrong_agent_indices"]) for r in rows),
                      correct=correct,attempted=attempts,committed=committed,
                      incorrect=committed-correct,cancelled=sum(r["cancelled"] for r in rows),
                      deferred=sum(r["deferred"] for r in rows),all_correct=all_correct,
                      functional_screen=protocol and all_correct,release_qualified=False,
                      paired_p95_established=False,matched_windows=None,descriptive_windows=None,
                      prior_32k_a_miss=True)
        def costs(group):
            service = sum(r["service_ns"] for r in group)
            process = sum(round(r["elapsed_s"]*1e9) for r in group)
            check(0<service<process,"bad work denominator")
            answered = sum(r["correct"] for r in group)
            total = sum(r["attempted"] for r in group)
            return dict(service_ns=service,process_ns=process,correct=answered,attempted=total,
                        correct_fraction=answered/total,
                        correct_tasks_per_minute=answered*60e9/service if resources else None,
                        process_correct_per_minute=answered*60e9/process if resources else None)
        result["all_measured_work"] = costs(rows)
        if complete:
            _,idle,loaded = rows
            result["loaded"] = costs([loaded])
            result["loaded_correct_tasks_per_minute"] = result["loaded"]["correct_tasks_per_minute"]
            result["final_kv_bytes"] = loaded["windows"][-1]["retained_kv_bytes"]
            if protocol:
                result["descriptive_windows"] = [
                    dict(index=i,ordinal=b["ordinal"],slot=b["slot"],idle_ns=a["visible_ns"],
                         loaded_ns=b["visible_ns"],first_callback_delta_ns=b["first_callback_ns"]-a["first_callback_ns"],
                         completion_delta_ns=b["terminal_ns"]-a["terminal_ns"],
                         within_ten_percent=b["visible_ns"]*10<=a["visible_ns"]*11)
                    for i,(a,b) in enumerate(zip(idle["windows"],loaded["windows"],strict=True))]
                if all_correct:
                    result["matched_windows"] = result["descriptive_windows"]
        return result


def parent_replay(ctx,folder,pin,stamp):
    check((pin,stamp)==(PIN8,STAMP8),"unregistered 8K qualification")
    parent = L["Study"](ctx,P["Sustained"])
    root = Path(folder)
    plan = parent.load(root,pin)
    report = parent.replay(root,stamp)
    check(report["pin"]==pin and plan["n"]==8192 and plan["sources"]==S["BASE"] and
          report["summary"]["complete"] is True and report["summary"]["functional_screen"] is True
          and [r["callbacks"] for r in report["runs"]]==[137,28,140],"unqualified 8K parent")
    reg = parent.parse(read(root,"registry.json",stamp))
    rows = [parent.parse(read(root,name,reg["files"][name])) for name in ("00.json","01.json","02.json")]
    check(VIS["review"](plan,report,rows)["visibility_valid"],"invalid 8K first callback")
    return plan,rows[-1]["ended_ns"]


class Study(L["Study"]):
    def __init__(self,ctx,parent):
        super().__init__(ctx,SustainedLong)
        self.parent,self.last = parent_replay(ctx,*parent)

    def plan(self,binary,n,profile):
        p = super().plan(binary,n,profile)
        controls(p)
        check(binary!=self.parent["binary"],"8K host reused")
        for k in ("checkpoint","inputs","host","ack","cap_bytes","memory_limit_exclusive","max_predictions",
                  "stops","maximum_missed_polls","swapouts","revision","timeout_s","driver","base_driver"):
            eq(p[k],self.parent[k],"changed "+k)
        return dict(p,short=dict(pin=PIN8,stamp=STAMP8,source=S["BASE"],binary=self.parent["binary"]))

    def attest(self,args):
        check(args.binary.resolve()==args.native.resolve()/".build/project/sustained32/project-probe",
              "wrong host")
        S["render"](args.base,args.native,True)
        return super().attest(args)

    def summarize(self,p,pin,records):
        check(records and self.last<records[0]["started_ns"],"wrong predecessor chronology")
        report = super().summarize(p,pin,records)
        if len(records)>1:
            check(self.policy.outcome(report["runs"][:-1],p)["prefix_safe"],
                  "measurement continued past failed control")
        return report

    def collect(self,args):
        if args.index:
            check(0<args.index<3,"index")
            report,_ = self.done(args.root,args.pin,args.index)
            check(report["summary"]["prefix_safe"],"hold after incomplete or unsafe control")
        out = super().collect(args)
        report,_ = self.done(args.root,args.pin,args.index+1)
        return dict(out,progress=report["summary"])


def study(tokenizer,parent):
    return Study(L["S"]["context"](L["ROOT"],Path(tokenizer)),parent)


def replay(root,stamp,tokenizer,parent):
    """Return only a fully replayed child, after full replay of its externally pinned parent."""
    return study(tokenizer,parent).replay(Path(root),stamp)


def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    for action in ("init","run","partial","seal","replay"):
        a = sub.add_parser(action)
        a.add_argument("root",type=Path)
        a.add_argument("--parent",nargs=3,required=True,metavar=("SEALED8","PIN8","STAMP8"))
        a.add_argument("--tokenizer",type=Path,required=True)
        if action in ("init","run"):
            for name in ("binary","model","fixtures","native"):
                a.add_argument("--"+name,type=Path,required=True)
            a.add_argument("--base",type=Path,default=HERE.parents[2]/"project-before-commit")
        if action=="init":
            a.add_argument("--n",type=int,choices=(N,),required=True)
            a.add_argument("--profile",choices=("screen",),required=True)
        if action in ("run","partial","seal"):
            a.add_argument("--pin",required=True)
        if action=="run":
            a.add_argument("--index",type=int,choices=(0,1,2),required=True)
        if action=="seal":
            a.add_argument("out",type=Path)
        if action=="replay":
            a.add_argument("--stamp",required=True)
    args = cli.parse_args()
    check_study = study(args.tokenizer,args.parent)
    if args.action=="init":
        print(check_study.register(args))
    elif args.action=="run":
        data = check_study.collect(args)
        print(encode(data).decode(),end="")
        if not data["progress"]["prefix_safe"]:
            raise SystemExit(1)
    elif args.action=="partial":
        count = len(list(args.root.glob("[0-9]*.json")))
        report,_ = check_study.done(args.root,args.pin,count)
        print(encode(report).decode(),end="")
    elif args.action=="seal":
        print(check_study.seal(args))
    elif args.action=="replay":
        print(encode(check_study.replay(args.root,args.stamp)).decode(),end="")


if __name__=="__main__":
    main()
