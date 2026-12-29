"""Which *generated* private IDs preceded an observed interruption? Post-replay only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
HELPER = HERE.parent/"ProjectWarmAnswers/review.py"
if HELPER.resolve()!=HELPER or sha256(HELPER.read_bytes()).hexdigest()!="80bb53d527639abe416cf5d4eb9368bdd7f1bf80928452077add0b51fd080509":
    raise ValueError("changed warm answer checker")
W = runpy.run_path(str(HELPER))
S,ROOT,A,B,T,N,NAMES,fields,need,pinned = (W[k] for k in
    ("S","ROOT","A","B","T","N","NAMES","fields","need","pinned"))
SIGNALS = (8,16)
# The separate ProjectLateReceiver/study.py forward and reverse cancellations.
LATE_CUT = 23
CONTRACT = ["combined","32704-receiver-003","natural","1","1","contract",A,B,T]


def timeline(*ns):
    need(all(type(t) is int and t>0 for t in ns) and list(ns)==sorted(ns),"invalid service order")


def private_start(ids,case):
    """Count one-based deliveries, matching the final complete field without substrings."""
    need(case["field_names"][-1]=="private" and ids[-1] in S["STOPS"],"missing private field or stop")
    code = [15+int(c) for c in case["expected"][-1]]
    need(len(code)==6 and ids[-8:-1]==[220,*code],"missing exact final private code")
    need(sum(ids[i:i+6]==code for i in range(len(ids)-5))==1,"ambiguous private mark")
    return len(ids)-6


def boundaries(cases,refs):
    left,right = (refs[k]["ids"] for k in (A,B))
    diff = next((i for i,(x,y) in enumerate(zip(left,right),1) if x!=y),None)
    start = [private_start(ids,cases[name]) for name,ids in ((A,left),(B,right))]
    need(diff is not None and start[0]+1<len(left),"no distinguishing ID or private feedback")
    return dict(stop_ordinal=len(left),other_agent_stop_ordinal=len(right),
                first_role_difference=diff,first_private_digit=start[0],other_agent_private_digit=start[1],
                first_after_private_feedback=start[0]+1,
                signals=[dict(ordinal=k,distinguishing=k>=diff,private_digit=k>=start[0],
                    private_feedback=k>start[0],ids_left_including_stop=len(left)-k) for k in SIGNALS])


def interruption(row,event,run,edge):
    """Distinguish signal, detection, drain and post-chat decode using host delivery observations."""
    value = event["value"]
    a,t = event[A],event["chat"]
    count = edge["stop_ordinal"]
    ticks,calls = a["token_times_ns"],a["callback_times_ns"]
    signal = event["signal_ns"]
    need(value in SIGNALS and event["trigger"]=="token" and len(calls)==len(ticks)==count,
         "decode signal")
    timeline(calls[value-1],signal,ticks[value])
    timeline(signal,event["submit_ns"],event["received_ns"])
    base = dict(index=row["index"],ring=row["arm"],signal=value,route=event["route"])
    if not run["on_time_service"]:
        need(event["route"]!=A or a["native_resume_ns"] is None,"hidden on-time delivery")
        return dict(base,resumed_a=False)
    fields(event,route=A,disposition="served",received_ns=t["received_ns"],submit_ns=t["enqueued_ns"],
           outcome_ns=t["end_ns"])
    fields(run,phase="decode",native_resumed=True)
    q,d = a["requested_ordinal"],a["drained_ordinal"]
    depth = {"one":1,"two":2}[row["arm"]]
    need(type(q) is type(d) is int and value<=q<=d<count and d==q+depth-1,"request and drain")
    timeline(calls[q-2],event["received_ns"],a["requested_ns"])
    timeline(calls[q-1],a["requested_ns"],ticks[q])
    timeline(calls[d-1],a["drained_ns"],t["begin_ns"],t["first_ns"],t["visible_ns"],
             t["last_ns"],t["end_ns"],t["return_ns"],a["resume_ns"],a["native_resume_ns"],
             ticks[d],calls[d],calls[-1],a["native_end_ns"],a["return_ns"],event[B]["received_ns"])
    need(a["polls"][-1]==dict(at_ns=t["begin_ns"],rows=N,layer=0),"pickup boundary")
    decoder = row["marker"]["decoders"][0]
    fields(decoder,slot=0,accepting=True,depth=depth)
    # First ID came from prefill. The resumed depth-two ring may have one
    # extra submission at natural stop. Only delivered IDs count as work here.
    fields(decoder["initial"],waited=d-1,submitted=d-1,max_inflight=depth)
    fields(decoder["resumed"],waited=count-d,submitted=count-d+1,max_inflight=2)
    return dict(base,resumed_a=True,requested=q,drained=d,remaining_ids_including_stop=count-d,
                role_distinct_at_drain=d>=edge["first_role_difference"],
                private_digit_at_drain=d>=edge["first_private_digit"],
                private_feedback_at_drain=d>=edge["first_after_private_feedback"])


def panel(sealed,edge,answer):
    p,report,rows = sealed
    observations = []
    for row,run in zip(rows,report["runs"],strict=True):
        event, = row["events"]
        preload = row["marker"]["preload"]
        # This reset check is meaningful but the preload and measured request
        # must not be presented as a test with *different* private content.
        fields(preload,prompt_sha256=event["chat"]["prompt_sha256"],ids=event["chat"]["ids"],
               cache_sha256=event["chat"]["cache_sha256"],retained_bytes=0,reused=0)
        if event["mode"]=="decode":
            observations.append(interruption(row,event,run,edge))
    need(len(observations)==8 and all(sum(o["signal"]==n and o["ring"]==r for o in observations)==2
         for n in SIGNALS for r in ("one","two")),"missing matched decode opportunities")
    resumed = [o for o in observations if o["resumed_a"]]
    return dict(pin=report["pin"],correct_stopped_requests=answer["correct_requests"],
                repeated_correct=answer["service_correct"],repeated_requests=answer["service_checks"],
                delivered_ids=answer["service_ids"],same_chat_preloads=len(rows),
                missed_windows=answer["missed_service_windows"],unsafe_processes=answer["unsafe_processes"],
                signal_cases=len(observations),actual_a_resumes=len(resumed),
                after_role_difference=sum(o["role_distinct_at_drain"] for o in resumed),
                after_private_digit=sum(o["private_digit_at_drain"] for o in resumed),
                after_private_feedback=sum(o["private_feedback_at_drain"] for o in resumed),
                after_private_feedback_by_ring={ring:sum(o["private_feedback_at_drain"]
                    for o in resumed if o["ring"]==ring) for ring in ("one","two")},
                remaining_ids_including_stop=sum(o["remaining_ids_including_stop"] for o in resumed),
                observations=observations)


def read_control(triple):
    folder,pin,stamp = triple
    folder = Path(folder)
    need(not folder.is_symlink() and {p.name for p in folder.iterdir()}==
         {"plan.json","registry.json","verified.json","00.json"},"preflight inventory")
    reg = pinned(folder/"registry.json",stamp)
    fields(reg,schema=1,pin=pin)
    need(set(reg["files"])=={"00.json"},"preflight cardinality")
    return (pinned(folder/"plan.json",pin),pinned(folder/"verified.json",reg["report_sha256"]),
            pinned(folder/"00.json",reg["files"]["00.json"]))


def preflight(triple,refs,root,screen):
    _,pin,stamp = triple
    p,report,row = read_control(triple)
    fields(p,study="warm-keys",profile="contract",control=None,n=N,commands=[CONTRACT],arms=["contract"],
           profile_label=S["PROFILE"],key_group=32,value_group=64,row_bytes=48640,stage=W["STAGE"],
           sources=W["SOURCES"],checkpoint=S["MODEL"],controls=[refs[n] for n in NAMES])
    base,_,meta,_ = S["archive"](root,W["SHARED"])
    fields(p["parent"],pin=meta["pin"],stamp=meta["evidence"],binary=base["binary_sha256"])
    g,_,hist,_ = S["archive"](root,S["WARM"])
    fields(p["g64"],pin=hist["pin"],stamp=hist["evidence"],binary=g["binary"])
    fields(p["receiver"],stage=S["STAGES"]["receiver"])
    need(len({p["binary"],p["receiver"]["binary"],g["binary"],base["binary_sha256"]})==4,
         "aliased preflight binary")
    fields(report,pin=pin,scores=p["scores"])
    fields(report["summary"],complete=True,contract_verified=True,receiver=B,cancelled_prefix_ids=4,
           matched_active_states=3,delivered_ids=63,removals=1,revoked_calls=3,
           timing_eligible=False,paired_p95_established=False,release_qualified=False)
    fields(row,pin=pin,index=0,arm="contract",marker=None)
    fields(row["trace"],command=CONTRACT,binary_sha256=p["binary"])
    timeline(p["parent"]["ended_ns"],p["receiver"]["ended_ns"],row["started_ns"],row["ended_ns"])
    if screen is not None:
        plan,_,records = screen
        fields(plan,**{k:v for k,v in p.items() if k not in ("profile","commands","arms","control")})
        fields(plan["control"],pin=pin,stamp=stamp,binary=p["binary"],stage=p["stage"],ended_ns=row["ended_ns"])
        need(row["ended_ns"]<records[0]["started_ns"],"control ended after service")
    a,b,t = row["events"]
    final = {str(i):S["state"](refs[n]) for i,n in enumerate(NAMES)}
    tx = a["contract"]
    for i,(e,n) in enumerate(zip((a,b,t),NAMES,strict=True)):
        fields(e,**refs[n],forced=False,slot=i,case=n,reuse_enabled=i!=2,reused=30660 if i==1 else 0,
               final=final,deferral=None,owner_denied=True,contract=tx,trigger="contract",run=CONTRACT[1])
    survivors = {k:final[k] for k in ("0","2")}
    fields(tx,before=survivors,after=survivors,ids=b["ids"][:4],admission=b["admission"],removals=1,revoked_calls=3)
    ticks = tx["token_times_ns"]
    need(len(ticks)==4 and tx["ids"]==a["ids"][:4],"unexpected cancellation prefix")
    timeline(a["end_ns"],tx["start_ns"],*ticks,tx["end_ns"],b["start_ns"],b["end_ns"],
             tx["revoke_ns"],tx["revoked_ns"],row["ack_ns"])
    return dict(pin=pin,stamp=stamp,cancelled_role=B,cancelled_delivery_count=4,
                cancelled_ids_distinguish_role=False,unchanged_committed_slots=[0,2],
                retry_matched_fresh=True,warm_sender_cancelled=False,aborted_cache_observed=False)


def review(root=ROOT,*,control=None,screen=None):
    """Inputs are complete, externally pinned, primary-replayed seals. Never open work folders."""
    root = Path(root)
    need(screen is None or control is not None,"a K32 screen requires the same-binary preflight")
    cases,_,refs,_ = W["anchors"](root)
    answer = W["review"](root,screen=screen)
    edges = {name:boundaries(cases,group) for name,group in refs.items()}
    fields(edges["k32"],first_role_difference=22,first_private_digit=22,other_agent_private_digit=22,
           first_after_private_feedback=LATE_CUT,stop_ordinal=28)
    fields(edges["g64"],first_role_difference=5,first_private_digit=15,stop_ordinal=21)
    _,_,g,_ = S["archive"](root,S["WARM"])
    old = W["read_seal"]((root/"project-cycle2/evidence"/S["WARM"]/"data",g["pin"],g["evidence"]))
    new = None if screen is None else W["read_seal"](screen)
    control_result = None if control is None else preflight(control,refs["k32"],root,new)
    left,right = [refs[width][A]["ids"] for width in ("g64","k32")]
    diff = next((i for i,(x,y) in enumerate(zip(left,right),1) if x!=y),None)
    need(diff==5,"unrecognized cross-profile trajectory")
    return dict(bounds_from_natural_controls=edges,g64=panel(old,edges["g64"],answer["g64"]),
                k32=None if new is None else panel(new,edges["k32"],answer["k32"]),
                k32_preflight=control_result,k32_service_screen_passed=answer["warm_screen_passed"],
                late_receiver_design=dict(cut=LATE_CUT,receiver_orders=[B,A],design_only=True,
                    g64_a_reaches_cut=edges["g64"]["stop_ordinal"]>=LATE_CUT,warm_sender_test=False),
                first_cross_profile_a_difference=diff,
                matched_generated_history=all(left[:k]==right[:k] for k in SIGNALS),transfer_of_g64_p95=False,
                distinct_private_preload_tested=False,physical_erasure_proven=False,release_qualified=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    for key in ("control","screen"):
        parser.add_argument("--"+key,nargs=3,metavar=("DATA","PIN","STAMP"))
    print(json.dumps(review(**vars(parser.parse_args())),sort_keys=True,indent=2,allow_nan=False))
