"""Two one-shot dictionary audits. Only run may start the guarded benchmark."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import runpy
import shutil
import signal
import subprocess
import tempfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TOOLS=HERE.parent/"ProjectActivationCounts"
PINS={"stage.py":"4c188cf475f04b65aba52b83fd174d98fc5f5a1d2bd1fd3390184340409c6045",
      "verify.py":"91760f0483fd802a698e17914f3d8628e3a4fa6f1923ccb46408ebcf0390c426"}
FAIL=("host","authorization","active","build","identity","input","busy","power","swap",
      "disk","launch","timeout","sampling","peak","exit","route","answer","postflight",
      "interrupted","storage")
GUARD=("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")
LIMIT=12<<30
TTL=360
COMMAND=["probe","input.json","--max-tokens","64","--kv-bits","4"]
SIZES=(8192,32704)


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def helper(path,pin):
    check(path.resolve(strict=True)==path and sha256(path.read_bytes()).hexdigest()==pin,"changed helper")
    return runpy.run_path(str(path))


G=helper(HERE.parent/"ProjectG32Check/g32.py","1610d2d84391af27cda3c573caee89820517a448c982afac1802c9f54abc803c")
IO=helper(HERE.parent/"ProjectFastK32Check/launch.py","a2a4043a259612db18e52575a98160af56be3ac8b50ca88e6c3b588ed68ac6c8")
stage,counts=(helper(TOOLS/k,v) for k,v in PINS.items())
lib=G["library"](ROOT)
long=runpy.run_path(str(ROOT/"scripts/long_context.py"))
reg,classic,driver,parse,positive=(lib[k] for k in ("reg","classic","driver","parse","positive"))
bounded,encode,digest=(G[k] for k in ("bounded","encode","digest"))


def same(x,y,why):
    check(encode(x)==encode(y),why)


def put(path,obj):
    IO["sync_write"](path,encode(obj))


def registration(build):
    stage["validate"](build)
    jobs=[]
    for n in SIZES:
        ref,_=counts["reference"](n)
        jobs.append(dict(n=n,control=counts["CURRENT"][n],settings=ref["settings"],
                         prompt=ref["prompt_sha256"],cache=ref["cache_sha256"],
                         binary=build["binaries"][str(n)],command=COMMAND))
    return dict(schema=1,study="fresh-dictionary-distinct-rows",build=build,jobs=jobs,
                verifier=PINS,supervisor=digest(bounded(HERE/"study.py")),host=classic["HOST"],
                model=lib["assets"]["checkpoint_sha256"],max_seconds=TTL,max_gap_s=1.5,
                gpu_max=15,idle_min=65,load_checks=3,peak_exclusive=LIMIT,swapouts=0,power="AC Power",
                digest_only=True,reuse_tokens=0,timing_eligible=False)


def ready(load):
    return (type(load) is dict and set(load)=={"cpu_idle_pct","gpu_busy_pct"} and
            type(load["gpu_busy_pct"]) is int and 0<=load["gpu_busy_pct"]<=15 and
            type(load["cpu_idle_pct"]) is list and len(load["cpu_idle_pct"])==2 and
            all(type(v) is int and 65<=v<=100 for v in load["cpu_idle_pct"]))


def before_launch(measure):
    # This is a bounded wait for an idle device. It cannot retry a launched probe.
    for _ in range(3):
        load=measure()
        if ready(load):
            return load
    raise ValueError("busy")


def summary(job,event,previous,last):
    n=job["n"]
    check(set(event)=={"row","marker","process","counts","stderr_sha256","resident","footprint"} and
          all(type(event[k]) is int and 0<event[k]<LIMIT for k in ("resident","footprint")),"capture fields")
    row,trace,values=event["row"],event["process"],event["counts"]
    result=counts["verify"](n,row,values)
    check(ready(row["before"]) and row["binary_sha256"]==job["binary"] and
          type(row["created_unix"]) is int and positive(row["ended_unix"]) and
          type(row["peak_rss_bytes"]) is int and 0<row["peak_rss_bytes"]<LIMIT and
          all(positive(row[k]) for k in ("ttft_s","first_text_s","decode_tps","peak_gib")) and
          row["first_text_s"]>=row["ttft_s"],"trial guard")
    side=(" ".join(row["marker"])+f'\nstate {n} {n*46080} {row["cache_sha256"]}\n').encode()
    raw=side+counts["PREFIX"]+encode([n,values])
    check(digest(raw)==event["stderr_sha256"] and counts["parse"](raw,n)==values,"audit marker")
    check(set(trace)=={"command","binary_sha256","attempted","samples","missed","exit_poll",
                       "power_start","power_end","swapouts","spawn_ns","elapsed_s","wall_s",
                       "sampled_peak_bytes","previous"} and trace["previous"]==previous,"trace identity")
    duration=max(row["first_text_s"],row["ttft_s"]+63/row["decode_tps"])
    proc=classic["process"](trace,COMMAND,job["binary"],duration)
    check(type(trace["exit_poll"]) is bool and proc["power"]=="AC Power" and
          proc["sampled_below_12_gib"] and proc["samples"]>=2 and
          proc["missed_polls"]==proc["possible_exit_polls"]==int(trace["exit_poll"]) and
          0<proc["elapsed_s"]<=TTL and row["peak_gib"]*2**30==proc["sampled_peak_bytes"],"process controls")
    start=trace["spawn_ns"]
    check(type(start) is int and start>last and start//10**9==row["created_unix"],"launch origin")
    end=start+round(proc["wall_s"]*1e9)
    check(abs(row["ended_unix"]-end/1e9)<1e-6,"launch completion")
    ticks=[0]+[x["seconds"] for x in trace["samples"]]+trace["missed"]+[proc["elapsed_s"]]
    gap=max(b-a for a,b in zip(ticks,ticks[1:]))
    check(ticks==sorted(ticks) and gap<=1.5 and (not trace["exit_poll"] or ticks[-1]-ticks[-2]<.5),
          "incomplete sampling")
    check(result["reuse_authorized"] is False and row["reused_tokens"]==0,"unverified reuse")
    return dict(result,process=proc,peak_rss_bytes=row["peak_rss_bytes"],max_gap_s=gap,
                predictions=len(row["token_ids"]),active_bytes=row["active_bytes"],
                correct_positions=row["correct_positions"],exact=row["exact_answer"]),end


def marker(pin,previous,i):
    return dict(pin=pin,previous=previous,index=i,n=SIZES[i])


def review(root,pin,pending=False):
    check(root.resolve()==root and root.is_dir(),"evidence path")
    files={}
    def read(name):
        raw=bounded(root/name)
        obj=parse(raw)
        check(encode(obj)==raw,"record encoding")
        files[name]=digest(raw)
        return obj
    plan=read("plan.json")
    check(pin==files["plan.json"],"wrong plan")
    same(plan,registration(plan["build"]),"changed registration")
    previous,last,rows,stop=pin,0,[],None
    for i,job in enumerate(plan["jobs"]):
        key=f"{i:02}"
        if not (root/(key+".started")).exists():
            break
        mark=read(key+".started")
        same(mark,marker(pin,previous,i),"marker chain")
        if (root/(key+".failure.json")).exists():
            stop=read(key+".failure.json")
            check(set(stop)=={"marker","phase","exit_code","peak_bytes","sample_count"} and
                  stop["phase"] in FAIL and
                  all(type(stop[k]) is int and stop[k]>=0 for k in ("peak_bytes","sample_count")) and
                  (stop["exit_code"] is None or type(stop["exit_code"]) is int),"failure receipt")
            same(stop["marker"],mark,"failure marker")
            break
        event=read(key+".json")
        same(event["marker"],mark,"missing launch link")
        row,last=summary(job,event,previous,last)
        rows.append(row)
        previous=files[key+".json"]
    complete=len(rows)==2 and stop is None
    check(complete or stop or pending,"unclosed test")
    check({p.name for p in root.iterdir()}==set(files),"private or extra files")
    doc=dict(pin=pin,evidence=digest(encode(files)),complete=complete,failure=stop,
             verified=len(rows),rows=rows,timing_eligible=False,reuse_authorized=False,
             release_qualified=False,retire_both=complete and all(r["below_three_pct"] for r in rows))
    return plan,files,doc


def seal(root,pin,out):
    _,files,doc=review(root,pin)
    check(not out.exists() and out.resolve()==out and root not in out.parents,"unsafe export")
    out.mkdir(mode=0o700)
    for name,stamp in files.items():
        IO["sync_write"](out/name,bounded(root/name,stamp))
    same(doc,review(out,pin)[2],"export drift")
    return doc


def guard(base,root):
    check(driver["power"]()=="AC Power","power")
    check(driver["system_swaps"]()==base,"swap")
    check(shutil.disk_usage(root).free>10<<30,"disk")


def capture(root,cli,model,job,mark,state):
    n=job["n"]
    state["phase"]="input"
    tok=lib["work"]["tokenizer"](model/"tokenizer.json")
    ref,_=counts["reference"](n)
    ids,_=long["prompt"](tok,n,ref["seed"],document="dictionary")
    check(lib["valid_ids"](ids,n) and long["compare"]["fingerprint"](ids)==job["prompt"],"input")
    prompt=root/COMMAND[1]
    IO["sync_write"](prompt,encode(ids))
    env={k:v for k,v in os.environ.items() if k in ("TMPDIR","HOME","LANG","PATH",*GUARD)}
    env.update(OSCILLA_MODEL_DIR=str(model),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",OS_DECODE_TRIAL="standard",OS_PREFILL_TRIAL="off",
               **job["settings"])
    state["phase"]="busy"
    load=before_launch(long["compare"]["pre_run_load"])
    base=driver["system_swaps"]()
    guard(base,root)
    trace=dict(command=COMMAND,binary_sha256=job["binary"],power_start="AC Power",swapouts=0,
               samples=[],missed=[],attempted=0,exit_poll=False,previous=mark["previous"])
    out,err=root/"stdout",root/"stderr"
    state["phase"]="launch"
    with out.open("xb") as data,err.open("xb") as log:
        start=time.monotonic()
        trace["spawn_ns"]=time.time_ns()
        with subprocess.Popen([cli,"probe",prompt,*COMMAND[2:]],stdin=subprocess.DEVNULL,stdout=data,
                              stderr=log,env=env) as child:
            def reap():
                pid,code,usage=os.wait4(child.pid,os.WNOHANG)
                if not pid:
                    return None
                child.returncode=os.waitstatus_to_exitcode(code)
                state["exit_code"]=child.returncode
                return usage
            try:
                next_poll=start+.75
                state["phase"]="sampling"
                while (usage:=reap()) is None:
                    left=next_poll-time.monotonic()
                    if left>0:
                        time.sleep(min(.025,left))
                        continue
                    guard(base,root)
                    check(time.monotonic()-start<TTL,"timeout")
                    trace["attempted"]+=1
                    try:
                        sample=driver["observe"](child.pid,start)
                    except (OSError,subprocess.SubprocessError,ValueError,KeyError):
                        trace["missed"].append(round(time.monotonic()-start,6))
                        before=bounded(out)
                        until=time.monotonic()+.25
                        while (usage:=reap()) is None and time.monotonic()<until:
                            time.sleep(.005)
                        check(usage is not None and child.returncode==0 and before==bounded(out),"sampling")
                        trace["exit_poll"]=True
                        break
                    peak=max(state["peak_bytes"],classic["estimate"](sample))
                    state.update(peak_bytes=peak,sample_count=state["sample_count"]+1)
                    check(peak<LIMIT,"peak")
                    trace["samples"].append(sample)
                    next_poll=time.monotonic()+.75
                state["phase"]="exit"
                check(child.returncode==0 and usage is not None,"exit")
            except BaseException:
                if child.returncode is None and child.poll() is None:
                    child.kill()
                raise
        finish=time.time_ns()
        trace.update(elapsed_s=time.monotonic()-start,wall_s=(finish-trace["spawn_ns"])/1e9,
                     sampled_peak_bytes=state["peak_bytes"],power_end="AC Power")
    guard(base,root)
    state["phase"]="route"
    raw=bounded(err)
    values=counts["parse"](raw,n)
    state["phase"]="answer"
    reply=parse(bounded(out))
    fields=set(("engine prefill prompt_ids kv_bits kv_allocated_bytes token_ids reused_tokens text ttft_s "
                "first_text_s decode_tps phys_footprint_peak_bytes resident_bytes").split())
    check(set(reply)==fields and reply["engine"]=="oscilla-cpp-metal" and reply["prefill"]=="mlx" and
          reply["prompt_ids"]==ids and reply["kv_bits"]==4 and reply["reused_tokens"]==0 and
          lib["valid_ids"](reply["token_ids"],64) and reply["token_ids"]==ref["token_ids"] and
          type(reply["text"]) is str,"answer")
    score=long["score"](tok,reply["token_ids"],ref["seed"])
    # The pinned CLI has no grouped or split modes. The native state marker
    # and the exact dispatch counters were both consumed by parse above.
    row=dict(n=n,document="dictionary",arm="core",completed=True,active_count=64,
             binary_sha256=job["binary"],settings=job["settings"],headers={},active_bytes=n*46080,
             cache_sha256=job["cache"],marker=ref["marker"],cache_bits=reply["kv_bits"],
             cache_allocated_bytes=reply["kv_allocated_bytes"],reused_tokens=reply["reused_tokens"],
             split_projections=0,overlapped_attention=0,grouped_prefill=False,prefill_step=2048,
             seed=ref["seed"],prompt_sha256=job["prompt"],rope_scaling=parse((model/"config.json").read_bytes())["rope_scaling"],
             correct_positions=score["correct_positions"],exact_answer=score["exact_answer"],
             token_ids=reply["token_ids"],tokens_sha256=long["compare"]["fingerprint"](reply["token_ids"]),
             before=load,created_unix=trace["spawn_ns"]//10**9,ended_unix=finish/1e9,
             peak_rss_bytes=usage.ru_maxrss,peak_gib=trace["sampled_peak_bytes"]/2**30,
             ram_bytes=driver["platform"]()["ram"],swapouts_pages=trace["swapouts"],
             **{k:reply[k] for k in ("first_text_s","ttft_s","decode_tps")})
    return dict(marker=mark,row=row,process=trace,counts=values,stderr_sha256=digest(raw),
                resident=reply["resident_bytes"],footprint=reply["phys_footprint_peak_bytes"])


def launch(args):
    root,pin,i=args.folder,args.pin,args.index
    plan,files,doc=review(root,pin,True)
    check(doc["failure"] is None and doc["verified"]==i and i in (0,1),"out of order")
    check(all(os.environ.get(k)=="1" for k in GUARD) and root.stat().st_mode&0o077==0,"authorization")
    previous=files["00.json"] if i else pin
    mark=marker(pin,previous,i)
    job=plan["jobs"][i]
    cli=args.slot/stage["NAMES"][job["n"]]/"oscilla"
    model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    def attest():
        same(stage["check"](args.pbench,args.slot),plan["build"],"build")
        same(reg["inspect"](model,cli),reg["registration"](job["binary"]),"identity")
    put(root/f"{i:02}.started",mark)
    state=dict(phase="host",exit_code=None,peak_bytes=0,sample_count=0)
    try:
        same(driver["platform"](),classic["HOST"],"host")
        state["phase"]="identity"
        attest()
        state["phase"]="input"
        with tempfile.TemporaryDirectory(dir=root.parent,prefix="count-") as tmp:
            event=capture(Path(tmp),cli,model,job,mark,state)
        state["phase"]="postflight"
        attest()
        summary(job,event,previous,0)
        state["phase"]="storage"
        put(root/f"{i:02}.json",event)
    except BaseException as exc:
        if isinstance(exc,(KeyboardInterrupt,InterruptedError)):
            state["phase"]="interrupted"
        elif str(exc) in FAIL:
            state["phase"]=str(exc)
        put(root/f"{i:02}.failure.json",dict(marker=mark,**state))
    return review(root,pin,True)[2]


def main():
    parser=ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="action",required=True)
    for name in ("init","run","seal","replay"):
        p=modes.add_parser(name)
        p.add_argument("folder",type=Path)
        if name in ("init","run"):
            p.add_argument("--pbench",type=Path,required=True)
            p.add_argument("--slot",type=Path,required=True)
        if name!="init":
            p.add_argument("--pin",required=True)
        if name=="run":
            p.add_argument("--index",type=int,choices=(0,1),required=True)
        if name=="seal":
            p.add_argument("--out",type=Path,required=True)
        if name=="replay":
            p.add_argument("--evidence",required=True)
    args=parser.parse_args()
    root=args.folder.absolute()
    args.folder=root
    if args.action=="init":
        p=registration(stage["check"](args.pbench,args.slot))
        root.mkdir(parents=True,mode=0o700,exist_ok=False)
        put(root/"plan.json",p)
        print(digest(encode(p)))
        return 0
    if args.action=="run":
        def interrupt(*_):
            raise InterruptedError()
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,interrupt)
        doc=launch(args)
    elif args.action=="seal":
        doc=seal(root,args.pin,args.out)
    else:
        doc=review(root,args.pin)[2]
        check(args.evidence==doc["evidence"],"evidence mismatch")
    print(encode(doc).decode(),end="")
    return int(args.action=="run" and doc["failure"] is not None)


if __name__=="__main__":
    os.umask(0o077)
    raise SystemExit(main())
