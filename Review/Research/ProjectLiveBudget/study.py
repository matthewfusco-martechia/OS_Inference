"""Four original NaturalState commands with an additional one-use budget veto. Only run can launch."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
import os
import runpy

HERE=Path(__file__).resolve().parent
GUARD="16c52086cca252514179ea35d547e4788c02c917f12ef69137d0d95aeb5c13f1"
source=HERE/"budget.py"
if source.resolve()!=source or sha256(source.read_bytes()).hexdigest()!=GUARD:
    raise ValueError("changed live budget")
G=runpy.run_path(str(source))
N,B,C,O,T,check,same,digest,enc=(G[k] for k in ("N","B","C","O","T","check","same","digest","enc"))
S,bounded,put=(N[k] for k in ("S","bounded","put"))
bind=C["bind"]
PHYSICAL=(0,1,8,9)
marker=bind(N["marker"],JOBS=[N["JOBS"][i] for i in PHYSICAL])
outer=bind(N["outer"],marker=marker)
FIELDS=("peak_bytes","peak_rss","resident","footprint")


def peak(row):
    # The monitor vetoes missing coverage. Preserve a sparse failure without
    # substituting zero for an unobserved counter.
    return max(row[k] for k in FIELDS if row[k] is not None)


def linked(timed,footprint,natural,decode):
    """Reauthenticate all of the prerequisite receipts. No process bound transfers from another build."""
    F=runpy.run_path(str(B["pin"](B["FOOTPRINT"])))
    f=F["link"](*footprint,*timed)
    same(f["shard_bytes"],G["SHARDS"],"unrecognized model geometry")
    check(f["disposition"]=="NotBounded" and f["allocation_bound_bytes"] is None,"unsupported parent")
    t=N["timed"](*timed)
    root,pin,stamp=natural
    p,_,report=N["review"](Path(root),pin,t,decode)
    rows=report["rows"]
    check(report["complete"] and report["verified"]==16 and report["failure"] is None
          and report["evidence"]==stamp and all(r["verified"] for r in rows),"natural parent")
    same(p["host"],dict(device="Apple M5 Pro",os="27.2",ram=G["RAM"]),"hardware identity")
    check(p["ac"]==B["AC"] and p["checkpoint"]==T["CHECKPOINT"],"checkpoint")
    fp=N["parse"](bounded(Path(footprint[0])/"plan.json",footprint[1]))
    check(not set(fp["build"]["binaries"].values()) & set(p["build"]["binaries"].values()),
          "binary collision")
    jobs=[]
    for i in PHYSICAL:
        job,r=p["jobs"][i],rows[i]
        check(job["document"]=="dictionary" and job["repeat"]==1 and job["index"]==i and
              job["arm"]==("original" if i%2==0 else "current") and
              r["outcome"]==("correct_stop" if i<8 else "wrong_stop"),"unexpected request")
        G["amount"](job)
        observations=[peak(row) for row in rows if row["n"]==job["n"] and row["route"]==job["route"]]
        check(len(observations)==4,"missing same-binary observations")
        jobs.append(dict(job,observed_veto=max(observations),active=r["active_sha256"],outcome=r["outcome"]))
    links={k:dict(plan=x[1],evidence=x[2]) for k,x in
           (("natural",natural),("footprint",footprint),("timed",timed))}
    return dict(schema=1,study="live-budget-v1",jobs=jobs,parents=links,build=p["build"],
                checkpoint=p["checkpoint"],host=p["host"],policy=G["POLICY"],
                code=dict(study=digest(bounded(HERE/"study.py")),guard=GUARD,parents=G["PINS"]),
                settings=dict(command=p["command"],flag=p["flag"],external_authority_required=True,
                              retry=False,adaptive_selection=False,release=False))


def registration(build,plan):
    same(build,plan["build"],"only the sealed natural binaries")
    return plan


def init(a,plan):
    root=a.folder
    check(root.is_absolute() and root.resolve()==root and not root.exists() and ".build" in root.parts,
          "new private directory under .build")
    base=T["guarded"](root.parent)
    registration(S["inventory"](a.pbench,a.slot),plan)
    model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    N["verify_host"](base,root.parent,a.pbench,a.slot,plan,model,plan["jobs"][0])
    tok,_=N["decoder"](model/"tokenizer.json")
    for j in plan["jobs"][::2]:
        T["stimulus"](tok,j)
    N["A"]["guard"](base,root.parent)
    root.mkdir(mode=0o700)
    put(root/"plan.json",plan)
    return digest(enc(plan))


def validate(item,j,mark,decode):
    """Validate even a rejection. A missing or uncertain send can never become success."""
    check(type(item) is dict and set(item)=={"proof","observation"},"wrapped observation")
    proof,raw=item["proof"],item["observation"]
    same(raw["marker"],mark,"attempt")
    event=raw.get("event")
    if event is None:
        check(set(raw)=={"marker","failure","spent_ns"} and raw["failure"] in N["FAIL"] and
              C["positive"](raw["spent_ns"]),"failed capture")
        row=dict(status=raw["failure"],supervision_ns=raw["spent_ns"],issues=[raw["failure"]])
    else:
        check(set(raw)=={"marker","event"},"extra payload")
        row=N["validate"](event,j,mark,decode)
    if proof is None:
        check(event is None and row["issues"],"unobserved launch")
        return dict(row,action="no_check")
    G["uint"](proof["base"])
    G["validate"](j,mark,proof,event)
    pre,ready=proof["pre"],proof["ready"]
    if pre:
        check(pre["end_ns"]<=row["supervision_ns"],"unaccounted preflight")
    reasons=[issue for checkpoint in (pre,ready) if checkpoint for issue in checkpoint["report"]["issues"]]
    if pre is None:
        action="check_failed"
    elif not pre["live"] or pre["report"]["issues"]:
        action="spawn_veto"
    elif ready is None:
        action="no_ready_proof"
    elif proof["send_ns"] is None:
        action="go_withheld"
    elif proof["sent_ns"] is None:
        action="send_uncertain"
    else:
        action="go_sent"
    if action!="go_sent" or reasons:
        row["issues"].append(action)
    row.update(action=action,budget_issues=reasons,pre=pre,ready=ready,send_ns=proof["send_ns"],
               sent_ns=proof["sent_ns"],dispatch_allowed=False)
    if "active_sha256" in row:
        if row["active_sha256"]!=j["active"] or row["outcome"]!=j["outcome"]:
            row["issues"].append("natural_drift")
        high=max(peak(row),ready["report"]["process_observed_bytes"])
        if high+G["CHAT"]>G["POLICY"]["host_inclusive"]:
            row["issues"].append("host_after")
        row.update(max_process_observation=high,observed_host_margin=G["LIMIT"]-high-G["CHAT"],
                   ready_wait_ns=proof["send_ns"]-row["launch_to_ready_ns"],
                   added_go_wait_ns=proof["send_ns"]-row["go_ns"],
                   send_duration_ns=proof["sent_ns"]-proof["send_ns"])
    return row


def review(root,pin,plan,decode):
    # Same marker/receipt/outer chain, original process clocks, monitor and scores.
    replay=bind(N["review"],registration=lambda b,_:registration(b,plan),
                marker=marker,validate=validate,summary=lambda rows:{})
    t=plan["parents"]["timed"]
    p,files,doc=replay(root,pin,dict(pin=t["plan"],evidence=t["evidence"]),decode)
    rows=doc["rows"]
    check(len(rows)==4 and all(r["arm"]==("original" if i%2==0 else "current")
          for i,r in enumerate(rows)),"incomplete registration")
    pairs=[]
    for ref,trial in zip(rows[::2],rows[1::2]):
        def result(r):
            if r["status"]=="deferred": return "untested"
            if not r["verified"]: return "rejected"
            return "verified_correct" if r["outcome"]=="correct_stop" else "verified_wrong"
        pairs.append(dict(n=ref["n"],reference=result(ref),candidate=result(trial),
                          reference_correct_and_verified=result(ref)=="verified_correct",
                          fallback_executed=False,selected=None))
    doc.update(complete=doc["verified"]==4,groups=pairs,parents=p["parents"],
               status="Stopped" if doc["failure"] else "NotBounded",
               fallback_authorized=False,scratch_bound_bytes=None,device_bound_bytes=None,
               attempts=sum(r["status"]!="deferred" for r in rows),
               known_supervision_ns=sum(r.get("supervision_ns",0) for r in rows),
               costs_complete=all("supervision_ns" in r for r in rows if r["status"]!="deferred"))
    return p,files,doc


def arm_capture(j,gate,check_inputs,cancel,origin):
    """Retain the original command builder, child, socket reader, coverage checks and wait4."""
    def live():
        return not cancel.is_set()

    gate.inspect(origin,None,live)
    proc=C["subprocess"]

    def guarded(cmd,**kw):
        check_inputs()
        if (gate.phase!="spawn" or not live() or
            monotonic_ns()-origin-gate.proof["pre"]["begin_ns"]>G["POLICY"]["max_sample_ns"]):
            raise ValueError("launch expired")
        return proc.Popen(cmd,**kw)

    sub=SimpleNamespace(Popen=guarded,DEVNULL=proc.DEVNULL,TimeoutExpired=proc.TimeoutExpired,
                        SubprocessError=proc.SubprocessError)
    # Stop the periodic sampler on crossing the separate host allowance too.
    monitor=bind(O["watch"],LIMIT=G["POLICY"]["host_inclusive"]-G["CHAT"]+1)
    capture=bind(O["collect"])
    capture.__kwdefaults__=dict(capture.__kwdefaults__,sampler=monitor)
    return bind(C["collect"],observe=gate.observe,subprocess=sub,O=dict(O,collect=capture))


def launch(a,plan):
    j=plan["jobs"][a.index]
    with ExitStack() as life:
        reg=T["reg"]
        lease=B["_Lease"](reg,reg["registration"](j["binary"]),life)
        inspect=bind(N["verify_host"],T=dict(T,reg=dict(reg,inspect=lease.inspect)))
        gate=None

        def capture(command,env,job,mark,decode,base,idle,cancel,tmp):
            nonlocal gate
            same(job,j,"request changed")
            path=command[2]
            raw=bounded(path)
            check(raw.endswith(b"\n") and digest(raw[:-1])==j["prompt_sha256"],"input")
            def revalidate():
                lease.recheck()
                same([lease.held[k][2][2] for k in B["SHARDS"]],G["SHARDS"],"model bytes")
                check(bounded(path)==raw and str(command[0])==str(lease.held["probe"][0]),"stale input")
                same(N["parse"](bounded(a.folder/f"{a.index:02}.started")),mark,"stale attempt")
                check(not any((a.folder/f"{a.index:02}.{s}").exists() for s in ("json","outer")),"spent")
                bounded(a.folder/"plan.json",a.pin)
            gate=G["Gate"](j,base,mark,revalidate)
            fn=arm_capture(j,gate,revalidate,cancel,monotonic_ns())
            return fn(command,env,job,mark,decode,base,idle,cancel,tmp)

        def record(path,obj):
            if path.suffix==".json":
                obj=dict(marker=obj["marker"],event=dict(proof=gate.proof if gate else None,observation=obj))
            put(path,obj)

        fn=bind(N["launch"],review=review,verify_host=inspect,marker=marker,put=record,
                C=dict(C,collect=capture))
        return fn(a,plan)


def replay(root,pin,evidence,timed,footprint,natural,tokenizer):
    decode=N["decoder"](tokenizer)[1]
    plan=linked(timed,footprint,natural,decode)
    report=review(Path(root),pin,plan,decode)[2]
    check(report["evidence"]==evidence,"seal")
    return report


def main():
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    for mode in ("init","run","outer","status","seal","replay"):
        c=sub.add_parser(mode)
        c.add_argument("folder",type=Path)
        if mode!="init":
            c.add_argument("--pin",required=True)
        if mode!="outer":
            for dep in ("natural","timed","footprint"):
                c.add_argument("--"+dep,nargs=3,required=True,metavar=("DIR","PIN","EVIDENCE"))
        if mode in ("init","run"):
            c.add_argument("--pbench",type=Path,required=True)
            c.add_argument("--slot",type=Path,required=True)
        elif mode!="outer":
            c.add_argument("--tokenizer",type=Path,required=True)
        if mode in ("run","outer"):
            c.add_argument("--index",type=int,choices=range(4),required=True)
        if mode=="outer":
            c.add_argument("--code",type=int,required=True)
        if mode=="seal":
            c.add_argument("--out",type=Path,required=True)
        if mode=="replay":
            c.add_argument("--evidence",required=True)
    a=cli.parse_args()
    if a.mode=="outer":
        outer(a.folder,a.pin,a.index,a.code)
        return 0
    live=a.mode in ("init","run")
    if live:
        check(all(os.environ.get(k)=="1" for k in T["GUARD"]),"queue authorization")
        a.tokenizer=Path(os.environ["OSCILLA_MODEL_DIR"])/"tokenizer.json"
    decode=N["decoder"](a.tokenizer)[1]
    plan=linked(a.timed,a.footprint,a.natural,decode)
    if a.mode=="init":
        print(init(a,plan))
        return 0
    if a.mode=="run":
        return launch(a,plan)
    if a.mode=="seal":
        doc=bind(N["seal"],review=review)(a.folder,a.pin,plan,decode,a.out)
    else:
        doc=review(a.folder,a.pin,plan,decode)[2]
        if a.mode=="replay":
            check(doc["evidence"]==a.evidence,"evidence")
    print(enc(doc).decode(),end="")
    return int(doc["failure"] is not None or (a.mode!="status" and not doc["complete"]))


if __name__=="__main__":
    os.umask(0o077)
    raise SystemExit(main())
