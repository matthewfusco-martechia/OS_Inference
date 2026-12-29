"""Operator pilot. Only collect can run a reader. Replay is portable."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
REVIEW="40dedee1017f914b21ac26d25903f8d2f63ace65f293d7026e6b7652682d604e"
if (HERE/"review.py").is_symlink() or sha256((HERE/"review.py").read_bytes()).hexdigest()!=REVIEW:
    raise ValueError("review changed")
A=runpy.run_path(str(HERE/"review.py"))
R,W,P,S,ROOT,NS,JOBS=(A[k] for k in ("R","W","P","S","ROOT","NS","JOBS"))
C,POWER=R["C"],R["POWER"]
check,put,sha,enc,read,same=(A[k] for k in ("check","put","sha","enc","read","same"))
driver=runpy.run_path(str(ROOT/"scripts/project/campaign.py"))
load=driver["capacity"]["compare"]["pre_run_load"]


def location(name):
    check(re.fullmatch(r"turn-window-[a-z0-9-]{1,40}",name),"use a new turn-window-NAME")
    path=ROOT/".build"/name
    check(path.resolve()==path and path.parent.is_dir(),"physical .build required")
    return path


def guard(origin=None):
    check(sys.platform=="darwin","Darwin required")
    P["locked"](R["HOST"])
    check(shutil.disk_usage(ROOT).free>3<<30,"space")
    now=C.boundary()
    A["clock"](now,origin)
    return now


def prepare(slot):
    guard()
    slot.mkdir(mode=0o700)
    build=R["build"](slot/"reader")
    guard()
    trial=slot/"trial"
    trial.mkdir(mode=0o700)
    doc=A["plan"](build)
    put(trial/"plan.json",doc)
    pin=sha(enc(doc))
    A["load"](trial,pin)
    return dict(pin=pin,stage=R["STAGE"],binary=build["binary"],launches=len(JOBS))


def identities(model):
    # Metadata retained in memory only. Match the six aligned files, not the 4x YaRN profile.
    def identity(st):
        return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns
    found=[]
    for name in C.MODEL:
        path=model/name
        st=path.stat()
        check(stat.S_ISREG(st.st_mode),"model member")
        found.append((identity(path.lstat()),path.resolve(strict=True),identity(st)))
    check(len({x[2][:2] for x in found})==len(found),"overlapping inputs")
    return found


def stable(reader,model,initial,doc,full=False):
    check(identities(model)==initial and R["ordinary"](reader/R["EXE"])
          and S["digest"](reader/R["EXE"])==doc["build"]["binary"]
          and R["ordinary"](S["FIXTURE"]) and S["digest"](S["FIXTURE"])==S["FIXTURE_PIN"],"inputs changed")
    if full:
        same(R["identity"](reader),doc["build"],"different executable or release")
        same({k:C.digest(model/k) for k in C.MODEL},C.MODEL,"aligned checkpoint required")
        check(identities(model)==initial,"model changed during check")


def sanitize(raw):
    required=set(("engine prefill prompt_ids kv_bits kv_allocated_bytes token_ids reused_tokens text ttft_s "
                  "first_text_s decode_tps phys_footprint_peak_bytes resident_bytes phase window memory").split())
    for i,x in enumerate((raw,raw["follow_up"])):
        check(set(x)==required|({"follow_up"} if not i else set()) and
              type(x["text"]) is str and all(type(x[k]) is int for k in ("reused_tokens","kv_bits","kv_allocated_bytes"))
              and type(x["prompt_ids"]) is list and len(x["prompt_ids"])==(16414 if i else 16384)
              and type(x["token_ids"]) is list and len(x["token_ids"])==(1 if i else 4)
              and all(type(v) is int and 0<=v<151936 for k in ("prompt_ids","token_ids") for v in x[k]),
              "unexpected CLI result")
    result=C.select(raw,False)
    for x,t in ((raw,result),(raw["follow_up"],result["warm"])):
        for k in ("phase","memory","window"):
            t[k]=x[k]
    return result,[raw["resident_bytes"],raw["follow_up"]["resident_bytes"]]


def cleanup(child):
    if child.returncode is not None:
        return
    if child.poll() is None:
        check(os.getpgid(child.pid)==child.pid and child.pid!=os.getpgrp(),"child group")
        try:
            os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=15)


def observe(child,spawn,begin,state,origin):
    samples=[]
    next_check=spawn+750_000_000
    def reaped():
        pid,code,usage=os.wait4(child.pid,os.WNOHANG)
        if not pid:
            return None
        finished=time.monotonic_ns()
        anchor=time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        state["exit"]=child.returncode=os.waitstatus_to_exitcode(code)
        return finished,anchor,time.time_ns()-begin,usage.ru_maxrss,samples
    while True:
        end=reaped()
        if end:
            return end
        now=time.monotonic_ns()
        check(now-spawn<A["CHILD"]*NS and now-origin["monotonic_ns"]<A["SERIES"]*NS,"deadline")
        if now<next_check:
            time.sleep(min(.02,(next_check-now)/NS))
            continue
        check(POWER.powered(),"power")
        A["clock"](C.boundary(),origin)
        # Reap again after power queries. An attempted but missed poll is terminal.
        end=reaped()
        if end:
            return end
        sample=driver["observe"](child.pid,spawn/NS)
        state["peak"]=max(state["peak"],A["classic"]["estimate"](sample))
        state["sample_count"]+=1
        check(state["peak"]<A["LIMIT"],"sampled peak")
        samples.append(sample)
        next_check=time.monotonic_ns()+750_000_000


def event(slot,doc,job,model,origin,previous,state):
    env={k:os.environ[k] for k in ("HOME","TMPDIR","LANG","PATH",*P["FLAGS"]) if k in os.environ}
    env.update(OSCILLA_MODEL_DIR=str(model),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",OS_FOLLOW_PHASE="1",OS_FOLLOW_FIXTURE=str(S["FIXTURE"]),
               OS_TURN_WINDOW=str(int(job["on"])),OS_TURN_AUDIT=str(int(job["audit"])),
               OS_TURN_PARENT_CHECK=str(int(job["challenge"])))
    state["phase"]="load"
    for _ in range(3):
        before=load()
        if A["ready"](before):
            break
    check(A["ready"](before),"idle gate")
    with tempfile.TemporaryFile(dir=slot) as out,tempfile.TemporaryFile(dir=slot) as err:
        state["phase"]="guard"
        start=guard(origin)
        state["phase"]="launch"
        spawn=time.monotonic_ns()
        begin=time.time_ns()
        launch=time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        child=subprocess.Popen([slot/"reader"/R["EXE"],*S["CLI"]],cwd=S["NATIVE"],env=env,
                               stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
        try:
            state["phase"]="sampling"
            finished,reap,wall,rss,samples=observe(child,spawn,begin,state,origin)
        finally:
            cleanup(child)
        state["phase"]="process"
        check(child.returncode==0 and 0<rss<A["LIMIT"],"reader failure")
        end=guard(origin)
        state["phase"]="output"
        check(0<out.tell()<=1<<20 and err.tell()==0,"stdout or stderr")
        out.seek(0)
        response=A["parse"](out.read())
    state["phase"]="answer"
    result,resident=sanitize(response)
    binary=doc["build"]["binary"]
    trace=dict(command=A["COMMAND"],binary_sha256=binary,attempted=len(samples),samples=samples,
               missed=[],power_start=start["power"],power_end=end["power"],swapouts=0,
               elapsed_s=(finished-spawn)/NS,wall_s=wall/NS,sampled_peak_bytes=state["peak"])
    return dict(job=job,previous=previous,binary=binary,start=start,end=end,before=before,
                spawn_ns=spawn,reaped_ns=finished,launch_mono_ns=launch,reap_mono_ns=reap,trace=trace,
                peak_rss=rss,resident=resident,exit=state["exit"],result=result)


def collect(slot,pin,model):
    root,reader=slot/"trial",slot/"reader"
    origin=guard()
    check(root.resolve()==root and {p.name for p in root.iterdir()}=={"plan.json"},"trial already started")
    doc=A["load"](root,pin)
    put(root/"started.json",origin)
    previous=sha(enc(origin))
    state=dict(phase="setup",exit=None,peak=0,sample_count=0)
    acquired=0
    anchor=None
    last=origin["monotonic_ns"]
    def interrupt(*_):
        state["phase"]="interrupted"
        raise RuntimeError("stopped")
    try:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP,signal.SIGALRM):
            signal.signal(sig,interrupt)
        signal.setitimer(signal.ITIMER_REAL,A["SERIES"])
        state["phase"]="model"
        model=model.resolve(strict=True)
        initial=identities(model)
        stable(reader,model,initial,doc,True)
        for job in JOBS:
            state.update(phase="binary",exit=None,peak=0,sample_count=0)
            A["load"](root,pin)
            stable(reader,model,initial,doc)
            row=event(slot,doc,job,model,origin,previous,state)
            state["phase"]="state"
            _,anchor,_=A["validate"](row,job,doc,origin,previous,last,anchor)
            state["phase"]="binary"
            stable(reader,model,initial,doc)
            state["phase"]="write"
            name="%02d.json"%job["index"]
            put(root/name,row)
            previous=sha(enc(row))
            last=row["end"]["monotonic_ns"]
            acquired+=1
            print(json.dumps(dict(verified=acquired,index=job["index"],audit=job["audit"],
                                  peak=state["peak"])),file=sys.stderr,flush=True)
        state["phase"]="final"
        stable(reader,model,initial,doc,True)
        pending,_=A["review"](root,pin,partial=True)
        check(pending["verified"]==len(JOBS),"missing event")
        tail=guard(origin)
        put(root/"closed.json",dict(pin=pin,previous=previous,end=tail))
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL,0)
        if not (root/"closed.json").exists():
            put(root/"failure.json",dict(pin=pin,index=acquired,previous=previous,**state))
            status,_=A["review"](root,pin,partial=True)
            print(json.dumps({k:status[k] for k in ("pin","evidence_sha256","failure","verified")}),flush=True)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    return A["review"](root,pin)[0]


def main():
    parser=ArgumentParser(description=__doc__)
    opts=parser.add_subparsers(dest="action",required=True)
    dry=opts.add_parser("dry")
    dry.add_argument("--source",type=Path,required=True)
    opts.add_parser("build").add_argument("name")
    run=opts.add_parser("collect")
    run.add_argument("name")
    run.add_argument("--pin",required=True)
    run.add_argument("--model",type=Path,required=True)
    replay=opts.add_parser("replay")
    replay.add_argument("root",type=Path)
    replay.add_argument("--pin",required=True)
    replay.add_argument("--evidence",required=True)
    replay.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    if args.action=="dry":
        return dict(stage=W["inventory"](R["stage"](args.source)),launches=len(JOBS),release=False)
    if args.action=="replay":
        return A["review"](args.root,args.pin,args.evidence,args.partial)[0]
    os.umask(0o077)
    slot=location(args.name)
    if args.action=="build":
        return prepare(slot)
    r=collect(slot,args.pin,args.model)
    return {k:r[k] for k in ("pin","evidence_sha256","complete","api_wins","service_signal",
                              "visible_misses_by_arm","timed_mean_ms")}


if __name__=="__main__":
    try:
        print(json.dumps(main(),allow_nan=False,sort_keys=True))
    except Exception as exc:
        raise SystemExit("Turn pilot stopped ("+type(exc).__name__+"). Preserve this slot.") from None
