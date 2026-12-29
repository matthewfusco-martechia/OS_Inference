"""Exclusive operator commands for one six-child series. Replay is offline."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import os
import runpy
import signal
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
REVIEW="428b09131baf31321d58e889684f073d77e18a0234743fc49d64af55ff1c87ce"
if (HERE/"review.py").resolve()!=HERE/"review.py" or sha256((HERE/"review.py").read_bytes()).hexdigest()!=REVIEW:
    raise ValueError("trial reviewer drift")
V=runpy.run_path(str(HERE/"review.py"))
B,D,A,Q,S,P,JOBS=(V[k] for k in ("B","D","A","Q","S","P","JOBS"))
L=B["L"]
check,enc,sha,put,same=(A[k] for k in ("check","enc","sha","put","same"))
SIGNALS=(signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM)
NS=10**9


def location(name):
    check(name==V["STUDY"],"fixed single attempt")
    slot=HERE.parents[1]/".build"/name
    check(slot.resolve()==slot and slot.parent.is_dir(),"physical scratch root")
    return slot


def after(origin,prior):
    check(origin["unix_ns"]>prior["complete_ns"],"parent completion required")


def prepare(slot,turn):
    prior=V["parent"](*turn)
    start=L["guard"]()
    after(start,prior)
    check(not slot.exists() and not slot.is_symlink(),"fresh slot required")
    def guard():
        now=L["guard"]()
        check(now["swapouts_pages"]==start["swapouts_pages"],"build swap activity")
        return now
    slot.mkdir(mode=0o700)
    try:
        for sig in SIGNALS:
            signal.signal(sig,cancel)
        build=B["build"](slot/"reader",guard)
        same(V["parent"](*turn),prior,"parent changed")
        guard()
        root=slot/"trial"
        root.mkdir(mode=0o700)
        doc=V["plan"](build,prior)
        put(root/"plan.json",doc)
        pin=sha(enc(doc))
        V["load"](root,pin,prior)
        return dict(pin=pin,stage=build["stage"],binary=build["binary"],cmlx=build["count"],
                    prerequisite=prior["evidence"],processes=len(JOBS))
    except BaseException:
        put(slot/"build-failure.json",dict(phase="build",parent=prior["evidence"]))
        raise


def stable(reader,model,model_id,doc,full=False):
    check(L["identities"](model)==model_id and B["R"]["ordinary"](reader/B["EXE"]) and
          S["digest"](reader/B["EXE"])==doc["build"]["binary"] and
          B["R"]["ordinary"](S["FIXTURE"]) and S["digest"](S["FIXTURE"])==S["FIXTURE_PIN"],
          "input substitution")
    if full:
        same(B["identity"](reader),doc["build"],"build changed")
        same({k:P["C"].digest(model/k) for k in P["C"].MODEL},P["C"].MODEL,"aligned checkpoint")
        check(L["identities"](model)==model_id,"checkpoint changed")


def environment(doc,job,model):
    env={k:os.environ[k] for k in ("HOME","TMPDIR","PATH","LANG",*P["FLAGS"]) if k in os.environ}
    same(job,JOBS[job["index"]],"registered job")
    flags=D["options"](job["ready"],job["audit"])
    same(flags,doc["proposal"]["flags"][job["index"]],"reader flags")
    env.update(flags,OSCILLA_MODEL_DIR=str(model),OS_FOLLOW_FIXTURE=str(S["FIXTURE"]),
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    return env


def cancel(*_):
    raise InterruptedError("cancelled")


def reset(phase):
    return dict(phase=phase,exit=None,peak=0,sample_count=0,launched=False,elapsed_ns=0,row_sha256=None)


def event(slot,doc,job,model,start,previous,state):
    env=environment(doc,job,model)
    state["phase"]="load"
    for _ in range(3):
        before=L["load"]()
        if A["ready"](before):
            break
    check(A["ready"](before),"idle gate")
    with tempfile.TemporaryFile(dir=slot) as out,tempfile.TemporaryFile(dir=slot) as err:
        state["phase"]="guard"
        boundary=L["guard"](start)
        state["phase"]="launch"
        child=None
        interrupted=False
        def defer(*_):
            nonlocal interrupted
            interrupted=True
        # Do not lose ownership between fork and installing the cleanup path.
        for sig in SIGNALS:
            signal.signal(sig,defer)
        try:
            spawn=time.monotonic_ns()
            begin=time.time_ns()
            launch=time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            child=subprocess.Popen([slot/"reader"/B["EXE"],*S["CLI"]],cwd=S["NATIVE"],env=env,
                                   stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
            state.update(launched=True,phase="sampling")
            for sig in SIGNALS:
                signal.signal(sig,cancel)
            if interrupted:
                cancel()
            end,reap,wall,rss,samples=L["observe"](child,spawn,begin,state,start)
        finally:
            for sig in SIGNALS:
                signal.signal(sig,defer)
            if child is not None:
                L["cleanup"](child)
                state.update(exit=child.returncode,elapsed_ns=time.monotonic_ns()-spawn)
            for sig in SIGNALS:
                signal.signal(sig,cancel)
            if interrupted:
                cancel()
        state["phase"]="worker" if state["exit"] in (76,77,78,79) else "process"
        check(child.returncode==0 and 0<rss<A["LIMIT"],"child failure")
        after_child=L["guard"](start)
        state["phase"]="output"
        check(0<out.tell()<=1<<20 and err.tell()==0,"incomplete output")
        out.seek(0)
        raw=A["parse"](out.read())
    state["phase"]="answer"
    result,resident=L["sanitize"](raw)
    binary=doc["build"]["binary"]
    trace=dict(command=A["COMMAND"],binary_sha256=binary,attempted=len(samples),samples=samples,
               missed=[],power_start=boundary["power"],power_end=after_child["power"],swapouts=0,
               elapsed_s=(end-spawn)/NS,wall_s=wall/NS,sampled_peak_bytes=state["peak"])
    return dict(job=job,previous=previous,binary=binary,start=boundary,end=after_child,before=before,
                spawn_ns=spawn,reaped_ns=end,launch_mono_ns=launch,reap_mono_ns=reap,trace=trace,
                peak_rss=rss,resident=resident,exit=state["exit"],result=result)


@contextmanager
def durable():
    old=signal.pthread_sigmask(signal.SIG_BLOCK,SIGNALS)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK,old)


def collect(slot,pin,model,turn):
    prior=V["parent"](*turn)
    root=slot/"trial"
    reader=slot/"reader"
    check(root.resolve()==root and reader.resolve()==reader and
          {p.name for p in slot.iterdir()}=={"trial","reader"} and
          {p.name for p in root.iterdir()}=={"plan.json"},"unspent registration")
    doc=V["load"](root,pin,prior)
    start=L["guard"]()
    after(start,prior)
    put(root/"started.json",start)
    previous=sha(enc(start))
    last=start["monotonic_ns"]
    count=0
    state=reset("setup")
    try:
        for sig in SIGNALS:
            signal.signal(sig,cancel)
        signal.setitimer(signal.ITIMER_REAL,A["SERIES"])
        state["phase"]="model"
        model=model.resolve(strict=True)
        identity=L["identities"](model)
        stable(reader,model,identity,doc,True)
        for job in JOBS:
            state=reset("binary")
            V["load"](root,pin,prior)
            stable(reader,model,identity,doc)
            row=event(slot,doc,job,model,start,previous,state)
            state.update(phase="state",row_sha256=sha(enc(row)))
            V["inspect"](row,job,doc,start,previous,last)
            state["phase"]="binary"
            stable(reader,model,identity,doc)
            state["phase"]="write"
            with durable():
                put(root/("%02d.json"%count),row)
                previous=state["row_sha256"]
                count+=1
                last=row["end"]["monotonic_ns"]
                state=reset("final")
            print(json.dumps(dict(verified=count,ready=job["ready"],audit=job["audit"],
                                  peak=row["trace"]["sampled_peak_bytes"])),file=sys.stderr,flush=True)
        stable(reader,model,identity,doc,True)
        state["phase"]="prerequisite"
        same(V["parent"](*turn),prior,"changed prerequisite")
        state["phase"]="final"
        pending,_=V["verify"](root,pin,prior,partial=True)
        check(pending["verified"]==len(JOBS),"record gap")
        tail=L["guard"](start)
        with durable():
            put(root/"closed.json",dict(pin=pin,previous=previous,end=tail))
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL,0)
        if not (root/"closed.json").exists():
            if isinstance(error,InterruptedError):
                state["phase"]="interrupted"
            with durable():
                put(root/"failure.json",dict(pin=pin,index=count,previous=previous,**state))
            summary=V["verify"](root,pin,prior,partial=True)[0]
            print(json.dumps({k:summary[k] for k in ("pin","evidence_sha256","failure","verified")}),
                  flush=True)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    return V["verify"](root,pin,prior)[0]


def main():
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    dry=sub.add_parser("dry")
    dry.add_argument("--source",action="store_true")
    for cmd in ("check-turn","build","collect","replay"):
        p=sub.add_parser(cmd)
        if cmd!="check-turn":
            p.add_argument("path")
        p.add_argument("--turn",type=Path,required=True)
        p.add_argument("--turn-pin",required=True)
        p.add_argument("--turn-evidence",required=True)
        if cmd in ("collect","replay"):
            p.add_argument("--pin",required=True)
        if cmd=="collect":
            p.add_argument("--model",type=Path,required=True)
        if cmd=="replay":
            p.add_argument("--evidence",required=True)
            p.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    if args.cmd=="dry":
        return dict(scope=V["STUDY"],source=B["dry"]() if args.source else B["STAGE"],
                    proposal=Q["proposal"](),launch=False,prerequisite="turn-window-02 required")
    turn=args.turn,args.turn_pin,args.turn_evidence
    if args.cmd=="check-turn":
        return V["parent"](*turn)
    if args.cmd=="replay":
        return V["replay"](args.path,args.pin,args.evidence,*turn,partial=args.partial)
    os.umask(0o077)
    slot=location(args.path)
    if args.cmd=="build":
        return prepare(slot,turn)
    out=collect(slot,args.pin,args.model,turn)
    return {k:out[k] for k in ("pin","evidence_sha256","verified","complete","covered_signal",
                               "timed_visible_misses","direct_audit_jobs","release")}


if __name__=="__main__":
    try:
        print(json.dumps(main(),sort_keys=True,allow_nan=False))
    except BaseException as exc:
        if isinstance(exc,SystemExit):
            raise
        raise SystemExit("First-turn trial stopped ("+type(exc).__name__+"). Keep the original slot.") from None
