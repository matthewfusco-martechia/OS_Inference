"""Collect deterministic ring drain, interruption and resume evidence. No throughput claims."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"contract.py"))
check,read,digest,encode = (C[k] for k in ("check","read","digest","encode"))
COLLECTOR = "8f6b1bd0bff34bc34646a82c936b8f68e82df7bd4f278ba81ca5fe03b263d2bc"
NATIVE = "07246cb67111dd164912a6d48204681f86077f3dd5896187c0822a3e1e678db7"
VERIFIER = "f85d16e927174a76ce5f9a52f4d7480ba6478575f8551561f328ae2bd31accc6"
CMD = ["dynamic","phase-dynamic","contract"]
ORIGINALS = ["forced-agent_a","forced-agent_b","forced-chat_short","natural-agent_a"]
# phase, arrival ID, actual delivered ID at interruption, served agent ID count,
# whether the agent resumed, and terminal state of each request.
RULES = (
    ("seed",4,5,64,True,"served","served"),
    ("first",1,1,64,True,"served","served"),
    ("reference",4,None,28,False,"served","served"),
    ("pending_stop",27,28,28,False,"served","served"),
    ("natural_resume",4,5,28,True,"served","served"),
    ("cancel_chat",4,5,64,True,"served","cancelled"),
    ("cancel_paused",4,5,5,False,"cancelled","served"),
    ("revoke_paused",4,5,5,False,"denied","served"),
    ("revoke_chat",4,5,64,True,"served","denied"),
    ("at_limit",63,64,64,False,"served","served"),
    ("prompt_ready",0,64,64,False,"served","served"))


def parent():
    read(HERE,"contract.py",COLLECTOR)
    read(HERE,"check_dynamic.py",VERIFIER)
    read(HERE,"check_live.py",C["VERIFIER"])
    return runpy.run_path(str(HERE/"check_dynamic.py"))


def plan(ctx,binary,src):
    check(src==NATIVE and C["H"]["receipt"](binary),"unexpected host or executable")
    parent()
    lease = ctx[0]["registration"](binary)
    return dict(schema=1,base=C["REV"],sources=NATIVE,host=ctx[0]["classic"]["HOST"],binary=binary,
                driver=digest(read(HERE,"dynamic.py")),secondary=VERIFIER,collector=COLLECTOR,
                sampler=digest(read(HERE.parent/"ProjectCombinedCheck","study.py")),
                checkpoint=lease["checkpoint_sha256"],inputs=lease["inputs_sha256"],
                original=C["study"]["anchors"](ctx,8192),command=CMD,phases=RULES,controls=ORIGINALS,
                deadline_s=640,hold_until_ack=True,profile="dynamic",cap_bytes=C["D"]["LIMIT"],
                resident_limit=12<<30,purpose="External cancellation and genuine private resume. "
                "Barrier-equipped synthetic observers preclude general latency and tail claims.")


def service(ctx,registered,events,ack):
    refs = [registered["original"][s] for s in ORIGINALS]
    witness = parent()["verify"](events,refs,CMD[1])
    fields = ctx[0]["classic"]["fields"]
    check(len(events)==len(RULES),"incomplete proof")
    out = []
    commits,discarded,count,committed = 0,0,0,{}
    end = 0
    for i,(r,rule) in enumerate(zip(events,RULES,strict=True)):
        phase,arrival,drain,n,resume,status_a,status_c = rule
        fields(r,"order",phase=phase,sequence=i,arrival_ordinal=arrival,drained_ordinal=drain,
               before=committed,owner_denied=True)
        check(end<r["clock_ns"]<r["end_ns"]<=r["audited_ns"]<=ack,"clock drift")
        end = r["audited_ns"]
        a,c = r["agent"],r["chat"]
        source = refs[3 if n==28 else a["slot"]]
        chat_n = 64 if status_c=="served" else 4
        for job,ref,total,status in ((a,source,n,status_a),(c,refs[2],chat_n,status_c)):
            fields(job,"delivered",prompt_sha256=ref["prompt_sha256"],ids=ref["ids"][:total],status=status)
            check(len(job["token_times_ns"])==total and all(
                  job["begin_ns"]<=t<=job["end_ns"] for t in job["token_times_ns"]),"callback clock")
            count += total
            if status=="served":
                active = {k:ref[k] for k in ("active_tokens","cache_sha256")}
                fields(job,"committed",**active)
                committed[str(job["slot"])] = active
                commits += 1
            else:
                fields(job,"discarded",active_tokens=None,allocated_bytes=None,cache_sha256=None)
                discarded += 1
        fields(r,"publication",after=committed)
        times = a["token_times_ns"]
        delivered = sum(t<c["begin_ns"] for t in times)
        expected = n if phase=="reference" else (0 if not arrival else drain)
        check(delivered==expected,"missed pickup or duplicate ID")
        check(all(t<c["begin_ns"] or t>r["resume_ns"] for t in times),"simultaneous lanes")
        check((r["native_resume_ns"] is not None)==resume and
              all(t>r["resume_ns"] for t in times[delivered:]),"resumed prematurely or after final stop")
        if resume:
            check(0<drain<n and r["resume_ns"]<=r["native_resume_ns"]<times[drain],"no post-resume ID")
        out.append(dict(phase=phase,arrival=arrival,delivered_before_chat=delivered,delivered_after_chat=n-delivered,
                        native_resumed=resume,chat_ids=chat_n,agent=status_a,chat=status_c,
                        queue_ms=(c["begin_ns"]-c["received_ns"])/1e6,
                        first_callback_ms=(c["token_times_ns"][0]-c["received_ns"])/1e6))
    fields(witness,"independent audit",status="verified",attempted_jobs=commits+discarded,native_resumes=5,
           delivered_ids=count,independent_controls=4,committed_slots=3)
    return dict(phases=out,secondary=witness,matched_ids=count,exact_commits=commits,nonpublications=discarded,
                terminal_ns=end,denied_retries=sum(len(x["denied_slots"]) for x in events),
                diagnostic="Queue and callback timings include forced synchronization and injected external actions.")


def bind(name,**extra):
    """Use immutable live measurement code in a private namespace, with the dynamic validation rules."""
    f = C[name]
    return FunctionType(f.__code__,dict(f.__globals__,CMD=CMD,plan=plan,**extra),name,f.__defaults__)


register = bind("register")
validate = bind("validate")
capture = bind("capture")
review = bind("review",validate=validate,service=service)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("init","capture","replay"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--pin")
    parser.add_argument("--stamp")
    parser.add_argument("--native",type=Path,default=C["ROOT"].parent/"project-dynamic")
    for key in ("model","fixtures","binary"):
        parser.add_argument("--"+key,type=Path)
    args = parser.parse_args()
    ctx = C["S"]["context"](C["ROOT"],args.tokenizer)
    if args.action=="init":
        print(register(ctx,args))
        return
    if args.action=="capture":
        capture(ctx,args,validate(ctx,args.root,args.pin))
    report = review(ctx,args.root,args.pin)
    stamp = digest(encode(report))
    if args.action=="replay":
        check(args.stamp==stamp,"evidence digest")
    print(json.dumps(dict(report,stamp=stamp),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
