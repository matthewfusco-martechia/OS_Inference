"""Two late live-sender observations after a verified K32 warm screen. No timing decision."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil

HERE=Path(__file__).resolve().parent
PINS={
    "ProjectLateWarm/stage.py":"2ab26e7c6a8af2f3a3192bfe35d7fd0002a625c1b7235a6edf851e75866c1005",
    "ProjectWarmKeys/study.py":"5fbd32ecc5b6d23f3f78af480823a80c314522f0bbaa0796d01db0142b6a53f7",
    "ProjectWarmParity/review.py":"3507eece65ce339f6c5e66f1c7359f2a5fe2bab217131ef4831a62c3759156f7",
}
STAGE="c910d8780438f6cf0529b72bb2bdc6b108a204a53a2fe6dbf597b212f51cbe31"
SOURCE="806d0e498b23811959933fd43a80947e1711af55e40497c6445a596d0648cf95"


def dependency(name):
    path=HERE.parent/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=PINS[name]:
        raise ValueError("changed late warm dependency")
    return runpy.run_path(str(path))


G,M,Q=map(dependency,PINS)
L,P,S,N,read,encode,digest,check=(M[k] for k in ("L","P","S","N","read","encode","digest","check"))
COMMANDS,ARMS,ROOT=G["COMMANDS"],G["ARMS"],G["ROOT"]
observe=M["bind"](Q["interruption"],SIGNALS=(23,))
receipt=M["K"]["H"]["receipt"]


def gap(parity):
    parent=parity["k32"]
    edge=parity["bounds_from_natural_controls"]["k32"]
    check(parity["k32_service_screen_passed"] is True and parity["k32_preflight"]["retry_matched_fresh"]
          and parent["actual_a_resumes"]==8 and not parent["missed_windows"] and not parent["unsafe_processes"]
          and (edge["first_role_difference"],edge["first_private_digit"],edge["first_after_private_feedback"],
               edge["stop_ordinal"],edge["other_agent_stop_ordinal"])==(22,22,23,28,28),
          "requires the complete verified K32 contract, service and answer boundaries")
    counts=parent["after_private_feedback_by_ring"]
    check(set(counts)==set(ARMS) and all(type(k) is int and 0<=k<=4 for k in counts.values())
          and sum(counts.values())==parent["after_private_feedback"],"unknown prior coverage")
    missing=[r for r in ARMS if not counts[r]]
    check(missing,"both depths already covered after private feedback")
    return dict(prior_after_feedback=counts,missing_depths=missing,edge=edge)


class Policy:
    marker=M["Screen"].marker
    options=staticmethod(M["Screen"].options)

    @staticmethod
    def verify(ctx,plan,event,marker,command,arm,ack):
        run=M["Screen"].verify(ctx,plan,event,marker,command,arm,ack)
        check(run["jobs"]==run["exact"]==3 and run["tokens"]==63 and run["warmup_ids"]==7
              and run["warmup_reused"]==0 and run["retention_bytes"]==36352*48640,
              "incomplete service or wrong final retained footprint")
        role=event["agent_a"]
        index=COMMANDS.index(command)
        observation=observe(dict(index=index,arm=arm,marker=marker),event,run,plan["coverage"]["edge"])
        if observation["resumed_a"]:
            remaining=observation["remaining_ids_including_stop"]-1
            check(observation["private_feedback_at_drain"] and 0<=remaining<=4 and
                  all(15<=x<=24 for x in role["ids"][observation["drained"]:-1]),
                  "not the registered private answer suffix")
            result="private_digit" if remaining else "stop_only"
        else:
            remaining=0
            result="terminal" if event["route"]=="agent_a" else "other_window"
        observation.update(result=result,private_digits_after_resume=remaining,
                           prior_after_feedback=plan["coverage"]["prior_after_feedback"][arm])
        return dict(run,feedback=observation)

    @staticmethod
    def outcome(rows,p):
        common=L["summary_common"](rows,N,"feedback")
        ok=common.pop("eligible")
        check(ok and all(0<r["sampled_peak_bytes"]<M["LIMIT"] for r in rows),"sample, swap or poll hold")
        complete=len(rows)==2
        obs=[r["feedback"] for r in rows]
        hits=[o["ring"] for o in obs if o["result"]=="private_digit"]
        return dict(common,complete=complete,planned=2,coverage=p["coverage"],observations=obs,
                    observed_active_states_match=True,resources_ok=ok,matched_preloads=len(rows),warmup_ids=7*len(rows),
                    genuine_resumes=sum(o["resumed_a"] for o in obs),
                    private_digit_depths=hits,missed_depths=[o["ring"] for o in obs if o["ring"] not in hits],
                    pending_depths=ARMS[len(rows):],late_feedback_verified=complete and hits==ARMS,
                    peak_required_kv_bytes=max(r["peak_required_kv_bytes"] for r in rows),
                    timing_eligible=False,paired_p95_established=False,live_cancellation_tested=False)


def claim(args,pin,register):
    # Private only. Bind a stage to one work directory, even if its plan is copied.
    stage=args.binary.parent
    stat=args.root.stat()
    identity=encode([pin,stat.st_dev,stat.st_ino])
    name=".late-warm-issued"
    if register:
        with (stage/name).open("xb") as f:
            f.write(identity)
    else:
        check(read(stage,name)==identity,"different work directory or registration")
        with (stage/f".late-warm-{args.index:02}.spent").open("xb") as f:
            f.write(identity)


class Study(L["Study"]):
    def __init__(self,ctx,plan,screen,coverage,prior):
        super().__init__(ctx,Policy)
        self.original,self.screen,self.coverage,self.prior=plan,screen,coverage,prior

    def plan(self,binary,n,profile):
        p=self.original
        check(n==N and profile=="feedback" and receipt(binary) and binary!=p["binary"]
              and all(binary!=p[k]["binary"] for k in ("parent","receiver","control","g64"))
              and digest(encode(p["controls"])[:-1])==M["G"]["CONTROL"]
              and p["binary"]==p["control"]["binary"] and p["stage"]==G["PARENT"]==M["STAGE"]
              and self.screen["pin"]==digest(encode(p)),"wrong feedback profile or binary")
        return dict(p,study="late-warm",profile=profile,binary=binary,stage=STAGE,sources=SOURCE,
                    adapter=digest(read(HERE,"study.py")),dependencies=PINS,
                    screen=self.screen,coverage=self.coverage,commands=COMMANDS,arms=ARMS,
                    purpose="One Qwen3 K32 live interruption at A delivery 23 per depth. No timing gate.")

    def attest(self,args):
        check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary,
              "absolute dedicated probe required")
        entry=G["check"](args.base,args.combined,args.binary.parent)
        check(digest(encode(entry))==STAGE and digest(encode(entry["files"]))==SOURCE,"staged files changed")
        P["sources"](ROOT,P["LIVE"],P["HOST"])
        return P["inspect"](self.ctx,args)

    def register(self,args):
        pin=super().register(args)
        claim(args,pin,True)
        return pin

    def collect(self,args):
        check(type(args.index) is int and 0<=args.index<2,"unknown index")
        self.load(args.root,args.pin)
        P["verify_inputs"](args.root,args.index)
        claim(args,args.pin,False)
        super().collect(args)
        summary=self.done(args.root,args.pin,args.index+1)[0]["summary"]
        return dict(observation=summary["observations"][-1],complete=summary["complete"],
                    late_feedback_verified=summary["late_feedback_verified"])

    def summarize(self,p,pin,records):
        check(0<len(records)<=2 and records[0]["started_ns"]>p["screen"]["ended_ns"],
              "empty, duplicate or overlapping observation")
        M["seen"](records,self.prior)
        return super().summarize(p,pin,records)


def prepare(ctx,parent,receiver,control,screen):
    check(all(v and len(v)==3 and receipt(v[1]) and receipt(v[2]) for v in
              (parent,receiver,control,screen)),"four external plan and registry pairs required")
    original=M["prepare"](ctx,parent,receiver,control)
    path,pin,stamp=screen
    p,s=M["E"]["_replay"](original,Path(path),pin,stamp)
    check(s["screen_pass"] is True and s["eligible"] and s["processes"]==16,"unsuccessful screen")
    coverage=gap(Q["review"](control=control,screen=screen))
    sealed,report,rows=Q["W"]["read_seal"](screen)
    check(encode(p)==encode(sealed) and encode(report["summary"])==encode(s),"parent changed")
    return Study(ctx,p,M["link"](pin,stamp,p["binary"],p["stage"],rows),coverage,
                 M["seen"](rows,original.prior))


def replay(folder,pin,stamp,tokenizer,parent,receiver,control,screen):
    study=prepare(S["context"](ROOT,Path(tokenizer)),parent,receiver,control,screen)
    check(receipt(stamp),"external seal required")
    study.load(Path(folder),pin)
    report=study.replay(Path(folder),stamp)
    check(report["pin"]==pin and report["summary"]["complete"],"wrong or incomplete registration")
    return report


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","init","run","partial","seal","replay"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--tokenizer",type=Path,required=True)
    for k in ("parent","receiver","control","screen"):
        parser.add_argument("--"+k,nargs=3,required=True,metavar=("DATA","PIN","STAMP"))
    parser.add_argument("--base",type=Path,default=ROOT.parent/"project-warm-interactive")
    parser.add_argument("--combined",type=Path,default=ROOT.parent/"project-combined")
    for k in ("binary","fixtures","model","out"):
        parser.add_argument("--"+k,type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--stamp")
    parser.add_argument("--index",type=int,choices=(0,1))
    a=parser.parse_args()
    os.umask(0o077)
    inputs=(a.parent,a.receiver,a.control,a.screen)
    if a.action=="replay":
        result=replay(a.root,a.pin,a.stamp,a.tokenizer,*inputs)
    else:
        study=prepare(S["context"](ROOT,a.tokenizer),*inputs)
        a.n,a.profile=N,"feedback"
        if a.action in ("init","run"):
            check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_REQUIRE_POWER")=="1"
                  and a.model and a.fixtures and a.binary and shutil.disk_usage(a.root.parent).free>10<<30,
                  "supervised powered slot and explicit inputs required")
        if a.action=="preflight":
            check(not a.root.exists() and not a.root.is_symlink(),"new work directory required")
            print(json.dumps(dict(screen=study.screen,coverage=study.coverage,commands=COMMANDS,arms=ARMS),
                             sort_keys=True,allow_nan=False))
            return
        if a.action=="init":
            print(study.register(a))
            return
        if a.action=="run":
            result=study.collect(a)
        elif a.action=="partial":
            n=len(list(a.root.glob("[0-9][0-9].json")))
            P["verify_inputs"](a.root,n)
            result=study.done(a.root,a.pin,n)[0]
        else:
            check(a.out and not a.root.resolve().is_relative_to(a.out.resolve())
                  and not a.out.resolve().is_relative_to(a.root.resolve()),"separate output required")
            print(study.seal(a))
            return
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
