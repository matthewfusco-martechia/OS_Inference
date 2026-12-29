"""Eight fresh G64 state observations. Only run can invoke a model."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
import signal
import subprocess
import tempfile
import time

HERE=Path(__file__).resolve().parent
STAGE="7f72be7e93be1342cca19ce8b46b56bd56ff4d138fed9a1cf7e7443ce6f8cc4d"
MONITOR="2f29c3f825ec9bdd2316887cf10425af95078cf1313f4ab05f1a27ff54410fe8"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def load(path,pin):
    check(path.resolve()==path and sha256(path.read_bytes()).hexdigest()==pin,"source drift")
    return runpy.run_path(str(path))


S=load(HERE/"stage.py",STAGE)
A=load(HERE.parent/"ProjectActivationCheck/study.py",MONITOR)
lib,reg,driver,classic,long=(A[k] for k in ("lib","reg","driver","classic","long"))
put,same,parse,enc,digest,bounded=(A[k] for k in ("put","same","parse","encode","digest","bounded"))
COMMAND,GUARD,LIMIT,TTL=(A[k] for k in ("COMMAND","GUARD","LIMIT","TTL"))
PLAN,ENTRIES=S["controls"]()
JOBS=[k for k in PLAN["schedule"] if k.endswith(("-8192-1","-32704-2"))]
SIG=b"TIMED_STATE "
FAIL=set(A["FAIL"]) | {"registration","state","cursor","response"}
NS=10**9
CLOCKS="setup_ns ready_ns turn_ns first_ns visible_ns last_ns drained_ns returned_ns audit_start_ns audit_end_ns".split()
FIELDS=set(CLOCKS+"schema route n count prompt_sha256 tokens_sha256 reused key_group value_group pitch allocated_bytes prompt_bytes prompt_after_sha256 active_rows active_bytes active_sha256".split())
CHECKPOINT=PLAN["checkpoint"]["checkpoint_sha256"]


def sha(h):
    return type(h) is str and len(h)==64 and set(h)<=set("0123456789abcdef") and h!="0"*64


def registration(build):
    S["validate"](build)
    jobs=[]
    for i,name in enumerate(JOBS):
        doc,arm,size,_=name.split("-")
        r=ENTRIES[name]["row"]
        variant=PLAN["variants"][size][arm]
        prefix=ENTRIES[f"audit-{arm}-{size}-0"]["row"]["cache_sha256"] if doc=="dictionary" else None
        jobs.append(dict(index=i,archive=name,n=int(size),document=doc,arm=arm,route=variant["build"],
                         binary=build["binaries"][variant["build"]],original_binary=variant["binary"],
                         settings=variant["settings"],prompt=r["prompt_sha256"],seed=r["seed"],
                         predictions=r["tokens_sha256"],dictionary_anchor=prefix,marker=r["marker"],
                         allocated=r["cache_allocated_bytes"],pitch=r["cache_allocated_bytes"]//46080))
    check(len(jobs)==8 and CHECKPOINT==lib["assets"]["checkpoint_sha256"],"wrong controls")
    return dict(schema=1,study="fresh-g64-postdrain-v1",ac=S["AC"],build=build,jobs=jobs,
                host=classic["HOST"],checkpoint=CHECKPOINT,tokenizer=PLAN["checkpoint"]["inputs_sha256"]["tokenizer.json"],
                code=dict(stage=STAGE,monitor=MONITOR,study=digest(bounded(HERE/"study.py"))),
                command=COMMAND,flag="OS_TIMED_STATE=1",power="AC Power",reuse=0,forced=64,
                max_seconds=TTL,poll_s=.75,exit_confirmation_s=.25,max_gap_s=1.5,power_clock_gap_s=.1,
                max_exit_lag_s=.5,peak_below=LIMIT,swapouts=0,gpu_max=15,idle_min=65,load_checks=3,
                timing_eligible=False,release_qualified=False)


def stimulus(tok,j):
    ids,_=long["prompt"](tok,j["n"],j["seed"],document=j["document"])
    check(lib["valid_ids"](ids,j["n"]) and long["compare"]["fingerprint"](ids)==j["prompt"],"input")
    return ids


def side(raw,j):
    # The existing native marker must precede this turn's sole state notice.
    tag=(" ".join(j["marker"])+"\n").encode() if j["marker"] else b""
    check(raw.startswith(tag+SIG) and raw.endswith(b"\n"),"route")
    line=raw[len(tag+SIG):-1]
    obj=parse(line)
    check(type(obj) is dict and set(obj)==FIELDS and
          json.dumps(obj,separators=(",",":"),allow_nan=False).encode()==line,"state")
    for k,x in obj.items():
        if k.endswith("_sha256"):
            check(sha(x),"state")
        elif k=="route":
            check(x in S["NAMES"],"route")
        else:
            check(type(x) is int and 0<=x<1<<63,"state")
    return obj


def trace(event,j,prev,end):
    t=event["process"]
    check(set(t)==set(("command binary_sha256 attempted samples missed exit_poll power_start power_end "
                       "swapouts spawn_ns elapsed_s wall_s sampled_peak_bytes previous").split()) and
          t["previous"]==prev and type(t["spawn_ns"]) is int and t["spawn_ns"]>end,"clock chain")
    a=event["state"]
    through=(a["turn_ns"]+a["audit_end_ns"])/NS
    stats=classic["process"](t,COMMAND,j["binary"],through)
    check(type(t["exit_poll"]) is bool and stats["power"]=="AC Power" and
          stats["sampled_below_12_gib"] and stats["samples"]>=2 and
          stats["missed_polls"]==stats["possible_exit_polls"]==int(t["exit_poll"]) and
          stats["elapsed_s"]<=TTL,"sampling")
    ticks=[0]+[x["seconds"] for x in t["samples"]]+t["missed"]+[stats["elapsed_s"]]
    gap=max(b-a for a,b in zip(ticks,ticks[1:]))
    check(ticks==sorted(ticks) and gap<=1.5 and (not t["exit_poll"] or ticks[-1]-ticks[-2]<.5),
          "coverage")
    check(all(type(event[k]) is int and 0<event[k]<LIMIT for k in ("resident","footprint","peak_rss")),
          "peak")
    return stats,gap,t["spawn_ns"]+round(stats["wall_s"]*NS)


def validate(event,j,prev,end):
    check(set(event)==set(("process state side_order stderr_sha256 before resident footprint peak_rss "
         "prompt_sha256 correct_positions exact_answer token_ids ttft_s first_text_s decode_tps "
         "cache_bits allocated_bytes reused preflight_ns postflight_ns").split()),"event fields")
    n=j["n"]
    a=event["state"]
    order=event["side_order"]
    check(type(order) is list and sorted(order)==sorted(FIELDS) and set(a)==FIELDS,"state serialization")
    prefix=(" ".join(j["marker"])+"\n").encode() if j["marker"] else b""
    raw=prefix+SIG+json.dumps({k:a[k] for k in order},separators=(",",":"),allow_nan=False).encode()+b"\n"
    check(digest(raw)==event["stderr_sha256"] and side(raw,j)==a,"stderr custody")
    fixed=dict(schema=1,route=j["route"],n=n,count=64,reused=0,key_group=64,value_group=64,
               pitch=j["pitch"],allocated_bytes=j["allocated"],prompt_bytes=n*46080,
               active_rows=n+63,active_bytes=(n+63)*46080)
    check(all(a[k]==v for k,v in fixed.items()) and
          a["prompt_sha256"]==event["prompt_sha256"]==j["prompt"] and
          a["tokens_sha256"]==long["compare"]["fingerprint"](event["token_ids"]) and
          a["allocated_bytes"]==event["allocated_bytes"]==a["pitch"]*46080 and
          a["active_sha256"]!=a["prompt_after_sha256"],"state geometry")
    check(all(type(event[k]) is int for k in ("reused","cache_bits","allocated_bytes","correct_positions",
                                                "preflight_ns","postflight_ns"))
          and event["reused"]==0 and event["cache_bits"]==4 and type(event["exact_answer"]) is bool
          and 0<=event["correct_positions"]<=8 and min(event["preflight_ns"],event["postflight_ns"])>0
          and lib["valid_ids"](event["token_ids"],64) and A["ready"](event["before"]),"response")
    check(all(type(event[k]) in (float,int) and math.isfinite(event[k]) and event[k]>0
              for k in ("ttft_s","first_text_s","decode_tps")),"clock types")
    check(0<a["setup_ns"]<a["ready_ns"]<=a["turn_ns"] and
          0<a["first_ns"]<=a["visible_ns"]<=a["last_ns"]<=a["drained_ns"]
          <=a["returned_ns"]<=a["audit_start_ns"]<a["audit_end_ns"] and
          round(event["ttft_s"]*NS)==a["first_ns"] and round(event["first_text_s"]*NS)==a["visible_ns"]
          and round((event["ttft_s"]+63/event["decode_tps"])*NS)==a["last_ns"],"clock identity")
    stats,gap,end=trace(event,j,prev,end)
    ref=ENTRIES[j["archive"]]["row"]
    issues=[]
    if event["token_ids"]!=ref["token_ids"] or a["tokens_sha256"]!=j["predictions"]:
        issues.append("predictions")
    if any(event[k]!=ref[k] for k in ("exact_answer","correct_positions")):
        issues.append("quality")
    if j["dictionary_anchor"] and a["prompt_after_sha256"]!=j["dictionary_anchor"]:
        issues.append("dictionary_state")
    result=dict(index=j["index"],job=j["archive"],route=j["route"],issues=issues,
                correct_positions=event["correct_positions"],exact_answer=event["exact_answer"],
                matched_ids=sum(x==y for x,y in zip(event["token_ids"],ref["token_ids"])),
                active_sha256=a["active_sha256"],prompt_after_sha256=a["prompt_after_sha256"],
                active_bytes=a["active_bytes"],allocated_bytes=a["allocated_bytes"],
                first_ns=a["first_ns"],visible_ns=a["visible_ns"],last_ns=a["last_ns"],
                after_last_to_drain_ns=a["drained_ns"]-a["last_ns"],
                drain_to_return_ns=a["returned_ns"]-a["drained_ns"],
                return_to_audit_ns=a["audit_start_ns"]-a["returned_ns"],
                audit_ns=a["audit_end_ns"]-a["audit_start_ns"],
                through_audit_ns=a["audit_end_ns"],entry_to_turn_ns=a["turn_ns"],
                process=stats,max_poll_gap_s=gap,preflight_ns=event["preflight_ns"],postflight_ns=event["postflight_ns"])
    return result,end


def marker(pin,previous,i):
    return dict(pin=pin,previous=previous,index=i,archive=JOBS[i])


def review(root,pin,pending=False):
    check(root.is_absolute() and root.resolve()==root and root.is_dir(),"absolute private records")
    files={}
    def read(key):
        raw=bounded(root/key)
        item=parse(raw)
        check(enc(item)==raw,"noncanonical receipt")
        files[key]=digest(raw)
        return item
    plan=read("plan.json")
    check(files["plan.json"]==pin,"plan")
    same(plan,registration(plan["build"]),"registration")
    previous,end,rows,stop=pin,0,[],None
    for i,j in enumerate(plan["jobs"]):
        key=f"{i:02}"
        if not (root/(key+".started")).exists():
            break
        mark=read(key+".started")
        same(mark,marker(pin,previous,i),"attempt chain")
        # A torn .started or missing terminal receipt burns the index.
        item=read(key+".json")
        same(item["marker"],mark,"wrong attempt")
        if "failure" in item:
            stop=item["failure"]
            check(set(item)=={"marker","failure"} and set(stop)=={"phase","exit_code","sample_count","peak_bytes"}
                  and stop["phase"] in FAIL and (stop["exit_code"] is None or type(stop["exit_code"]) is int)
                  and all(type(stop[k]) is int and stop[k]>=0 for k in ("sample_count","peak_bytes")),"failure")
            break
        check(set(item)=={"marker","event"},"record")
        row,end=validate(item["event"],j,previous,end)
        if i%2:
            for k in ("active_sha256","prompt_after_sha256"):
                if rows[-1][k]!=row[k]:
                    row["issues"].append("paired_"+k)
        rows.append(row)
        previous=files[key+".json"]
        if row["issues"]:
            stop=dict(index=i,issues=row["issues"])
            break
    complete=stop is None and len(rows)==8
    check(pending or complete or stop,"incomplete")
    check(set(files)=={p.name for p in root.iterdir()},"unknown file or continued after stop")
    return plan,files,dict(pin=pin,evidence=digest(enc(files)),complete=complete,failure=stop,rows=rows,
                           verified=sum(not r["issues"] for r in rows),timing_eligible=False,
                           release_qualified=False,adaptive_authority=False)


def seal(root,pin,out):
    _,files,report=review(root,pin)
    check(out.is_absolute() and out.resolve()==out and root not in out.parents,"unsafe export")
    out.mkdir(mode=0o700)
    for k,h in files.items():
        A["IO"]["sync_write"](out/k,bounded(root/k,h))
    same(report,review(out,pin)[2],"sealed replay")
    return report


def measure(tmp,cli,env,base,j,previous,state):
    out,err=tmp/"stdout",tmp/"stderr"
    trace=dict(command=COMMAND,binary_sha256=j["binary"],power_start="AC Power",swapouts=0,
               samples=[],missed=[],attempted=0,exit_poll=False,previous=previous)
    args=[cli,"probe",tmp/COMMAND[1],*COMMAND[2:]]
    state["phase"]="launch"
    with out.open("xb") as stdout,err.open("xb") as stderr:
        start=time.monotonic()
        trace["spawn_ns"]=time.time_ns()
        with subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,env=env) as child:
            def reap():
                pid,status,usage=os.wait4(child.pid,os.WNOHANG)
                if not pid:
                    return None
                state["exit_code"]=child.returncode=os.waitstatus_to_exitcode(status)
                return usage
            try:
                state["phase"]="sampling"
                next_poll=start+.75
                while (usage:=reap()) is None:
                    now=time.monotonic()
                    check(now-start<TTL,"timeout")
                    if now<next_poll:
                        time.sleep(min(.025,next_poll-now))
                        continue
                    A["guard"](base,tmp)
                    trace["attempted"]+=1
                    try:
                        sample=driver["observe"](child.pid,start)
                    except (subprocess.SubprocessError,OSError,ValueError,KeyError):
                        trace["missed"].append(round(time.monotonic()-start,6))
                        # A grace window is allowed only with a complete,
                        # unchanged response and a confirmed successful exit.
                        frozen=bounded(out)
                        until=time.monotonic()+.25
                        while (usage:=reap()) is None and time.monotonic()<until:
                            time.sleep(.005)
                        check(usage is not None and child.returncode==0 and frozen==bounded(out),"sampling")
                        trace["exit_poll"]=True
                        break
                    state["peak_bytes"]=max(state["peak_bytes"],classic["estimate"](sample))
                    state["sample_count"]+=1
                    check(state["peak_bytes"]<LIMIT,"peak")
                    trace["samples"].append(sample)
                    next_poll=time.monotonic()+.75
                state["phase"]="exit"
                check(child.returncode==0 and usage is not None,"exit")
            except BaseException:
                if child.returncode is None and child.poll() is None:
                    child.kill()
                raise
        ended=time.monotonic_ns()
        trace.update(elapsed_s=time.monotonic()-start,wall_s=(time.time_ns()-trace["spawn_ns"])/NS,
                     power_end="AC Power",sampled_peak_bytes=state["peak_bytes"])
    check(trace["elapsed_s"]<=TTL,"timeout")
    A["guard"](base,tmp)
    return trace,usage.ru_maxrss,round(start*NS),ended


def capture(tmp,cli,model,j,previous,state,base):
    state["phase"]="input"
    tok=lib["work"]["tokenizer"](model/"tokenizer.json")
    ids=stimulus(tok,j)
    A["IO"]["sync_write"](tmp/COMMAND[1],enc(ids))
    env={k:v for k,v in os.environ.items() if k in ("HOME","TMPDIR","LANG","PATH",*GUARD)}
    env.update(OSCILLA_MODEL_DIR=str(model),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",OS_DECODE_TRIAL="standard",OS_PREFILL_TRIAL="off",
               OS_TIMED_STATE="1",**j["settings"])
    state["phase"]="busy"
    before=A["before_launch"](long["compare"]["pre_run_load"])
    A["guard"](base,tmp)
    trace,rss,started,ended=measure(tmp,cli,env,base,j,previous,state)
    state["phase"]="route"
    raw=bounded(tmp/"stderr")
    stamp=side(raw,j)
    state["phase"]="response"
    response=parse(bounded(tmp/"stdout"))
    fields=set(("engine prefill prompt_ids kv_bits kv_allocated_bytes token_ids reused_tokens text ttft_s "
                "first_text_s decode_tps phys_footprint_peak_bytes resident_bytes").split())
    check(set(response)==fields and response["engine"]=="oscilla-cpp-metal" and response["prefill"]=="mlx"
          and type(response["text"]) is str and lib["valid_ids"](response["token_ids"],64)
          and lib["valid_ids"](response["prompt_ids"],j["n"]) and response["prompt_ids"]==ids,"response")
    score=long["score"](tok,response["token_ids"],j["seed"])
    return dict(process=trace,state=stamp,side_order=list(stamp),stderr_sha256=digest(raw),
                before=before,resident=response["resident_bytes"],footprint=response["phys_footprint_peak_bytes"],
                peak_rss=rss,prompt_sha256=long["compare"]["fingerprint"](response["prompt_ids"]),
                correct_positions=score["correct_positions"],exact_answer=score["exact_answer"],
                cache_bits=response["kv_bits"],allocated_bytes=response["kv_allocated_bytes"],
                reused=response["reused_tokens"],
                **{k:response[k] for k in ("token_ids","ttft_s","first_text_s","decode_tps")}),started,ended


def guarded(root):
    check(all(os.environ.get(k)=="1" for k in GUARD),"authorization")
    same(driver["platform"](),classic["HOST"],"host")
    check(os.sysconf("SC_PAGE_SIZE")==16384,"host")
    base=driver["system_swaps"]()
    A["guard"](base,root)
    return base


def launch(a):
    root,pin,i=a.folder,a.pin,a.index
    plan,files,doc=review(root,pin,pending=True)
    check(doc["failure"] is None and doc["verified"]==i and 0<=i<8,"out of order")
    check(all(os.environ.get(k)=="1" for k in GUARD) and root.stat().st_mode&0o077==0,"authorization")
    previous=pin if not i else files[f"{i-1:02}.json"]
    mark=marker(pin,previous,i)
    job=plan["jobs"][i]
    cli=a.slot/S["NAMES"][job["route"]]/"oscilla"
    state=dict(phase="host",exit_code=None,peak_bytes=0,sample_count=0)
    charged=time.monotonic_ns()
    put(root/f"{i:02}.started",mark)
    try:
        base=guarded(root)
        model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)

        def attest():
            same(S["inventory"](a.pbench,a.slot),plan["build"],"build")
            same(reg["inspect"](model,cli),reg["registration"](job["binary"]),"identity")
            same(driver["platform"](),classic["HOST"],"host")
            A["guard"](base,root)

        state["phase"]="identity"
        attest()
        with tempfile.TemporaryDirectory(dir=root.parent,prefix="timed-state-") as tmp:
            event,started,ended=capture(Path(tmp),cli,model,job,previous,state,base)
        state["phase"]="postflight"
        attest()
        event.update(preflight_ns=started-charged,postflight_ns=time.monotonic_ns()-ended)
        state["phase"]="sampling"
        validate(event,job,previous,0)
        item=dict(marker=mark,event=event)
    except BaseException as exc:
        if isinstance(exc,(KeyboardInterrupt,InterruptedError)):
            state["phase"]="interrupted"
        elif str(exc) in FAIL:
            state["phase"]=str(exc)
        item=dict(marker=mark,failure=state)
    put(root/f"{i:02}.json",item)
    return review(root,pin,pending=True)[2]


def init(a):
    root=a.folder
    check(root.resolve()==root and root.is_absolute() and not root.exists(),"new absolute folder")
    base=guarded(root.parent)
    plan=registration(S["inventory"](a.pbench,a.slot))
    model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    same(reg["inspect"](model,a.slot/"tsref"/"oscilla"),
         reg["registration"](plan["build"]["binaries"]["ref"]),"model")
    tok=lib["work"]["tokenizer"](model/"tokenizer.json")
    for j in plan["jobs"]:
        stimulus(tok,j)
    A["guard"](base,root.parent)
    root.mkdir(mode=0o700)
    put(root/"plan.json",plan)
    return digest(enc(plan))


def main():
    p=ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="action",required=True)
    for k in ("init","run","status","seal","replay"):
        cmd=modes.add_parser(k)
        cmd.add_argument("folder",type=Path)
        if k in ("init","run"):
            cmd.add_argument("--pbench",type=Path,required=True)
            cmd.add_argument("--slot",type=Path,required=True)
        if k!="init":
            cmd.add_argument("--pin",required=True)
        if k=="run":
            cmd.add_argument("--index",type=int,choices=range(8),required=True)
        if k=="seal":
            cmd.add_argument("--out",type=Path,required=True)
        if k=="replay":
            cmd.add_argument("--evidence",required=True)
    a=p.parse_args()
    if a.action=="init":
        print(init(a))
        return 0
    if a.action=="run":
        def stop(*_):
            raise InterruptedError()
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,stop)
        doc=launch(a)
    elif a.action=="seal":
        doc=seal(a.folder,a.pin,a.out)
    else:
        doc=review(a.folder,a.pin,pending=a.action=="status")[2]
        if a.action=="replay":
            check(a.evidence==doc["evidence"],"evidence")
    print(enc(doc).decode(),end="")
    return int(doc["failure"] is not None)


if __name__=="__main__":
    os.umask(0o077)
    raise SystemExit(main())
