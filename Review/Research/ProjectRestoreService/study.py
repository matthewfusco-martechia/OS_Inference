"""Supervised compound synthetic stress case. Only 'run' can launch a native process."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import tempfile
import time

HERE=Path(__file__).resolve().parent
RULES="0129668b42b443effee7c5b15bfe140f16d896edba8011d906d60a053ec2d90c"
if (HERE/"contract.py").is_symlink() or sha256((HERE/"contract.py").read_bytes()).hexdigest()!=RULES:
    raise ValueError("changed replay rules")
C=runpy.run_path(str(HERE/"contract.py"))
F,S,JOBS,check,same,digest,encode,parse,bounded=(C[k] for k in
        ("F","S","JOBS","check","same","digest","encode","parse","bounded"))
put,api,driver,reg=(F[k] for k in ("put","api","driver","reg"))
FAIL=F["FAIL"]|{"foreign","fresh","v9","admissions","branches","active","duplicate"}
BIN=S["BIN"]/"project-probe"


def prerequisite(fit8,fit32,ctx):
    """Authenticate both complete linked panels against the coordinator's external pins."""
    links=[]
    for spec,short,n in ((fit8,None,8192),(fit32,fit8,32704)):
        folder,pin,evidence=spec
        plan,_,review=F["inspect_records"](Path(folder),pin,short,ctx)
        check(review["size"]==n and review["complete"] and review["status"]=="complete"
              and review["evidence"]==evidence and review["terminal"]["cleaned"] is True
              and review["verified_predictions"]==384 and review["verified_active_caches"]==6,
              "incomplete fit prerequisite")
        links.append(dict(size=n,pin=pin,evidence=evidence,binary=review["binary"]))
    return dict(links=links,release=plan["build"]["release"])


def live(base,binary):
    b=Path(os.path.abspath(binary))
    root=b.parents[3]
    check(root/BIN==b and b.resolve(strict=True)==b,"source")
    return S["build_receipt"](base,root)


def plan(n,build,parents,ctx,short):
    check(type(n) is int and n in C["SHAPES"],"size")
    S["validate_build"](build)
    same(parents["release"],build["release"],"different Release inputs")
    check(build["binary"] not in [x["binary"] for x in parents["links"]],"source")
    link=None
    if n==32704:
        check(short and len(short)==3,"reviewed short panel required")
        folder,pin,stamp=short
        prior,_,review=inspect(Path(folder),pin,parents,ctx,None)
        check(review["complete"] and review["size"]==8192 and review["evidence"]==stamp,"short")
        same(build,prior["build"],"different service host")
        link=dict(pin=pin,evidence=stamp)
    else:
        check(short is None,"unexpected short panel")
    return dict(schema=1,size=n,profile="compound-synthetic-restore-service-v1",jobs=JOBS,
                fit=parents["links"],short=link,ceiling_bytes=C["CEILING"],reserve_bytes=C["RESERVE"],
                stages=S["receipt"](),build=build,collector=digest(bounded(HERE/"study.py")),rules=RULES,
                reviewed_fit_required=True,assets=reg["registration"](build["binary"]),platform=api["HOST"],
                manifest=F["verify"]["MANIFEST_PIN"],fixtures=C["compound"](n,ctx),parent=F["V9"][n],
                min_free_bytes=F["FREE"]+F["layout"](n,1)["archive_write_bytes"],
                sample_limit=F["LIMIT"],max_gpu_pct=15,max_gap_s=1.5,timeout_s=F["TTL"])


def registered(folder,pin,parents,ctx,short):
    check(not folder.is_symlink() and C["sha"](pin),"source")
    raw=bounded(folder/"plan.json",pin)
    p=parse(raw)
    check(encode(plan(p["size"],p["build"],parents,ctx,short))==raw,"registration")
    return p,C["controls"](p["size"],ctx)


def verify_record(p,i,rec,start,ctx,refs,fresh,previous):
    n=p["size"]
    check(set(rec)==set("start row trace loads exit_poll started_ns ended_ns elapsed_ns free_bytes archive_bytes".split()),
          "record fields")
    same(rec["start"],start,"launch link")
    same(rec["archive_bytes"],F["layout"](n,1)["archive_write_bytes"] if i>=5 else 0,"archive")
    check(type(rec["free_bytes"]) is int and rec["free_bytes"]>p["min_free_bytes"],"headroom")
    F["idle"](rec["loads"],i)
    a,b,d=(rec[k] for k in ("started_ns","ended_ns","elapsed_ns"))
    t,row=rec["trace"],rec["row"]
    check(set(t)==F["TRACE"] and all(C["clock"](x) for x in (a,b,d))
          and previous<a<b and d<=F["TTL"]*10**9 and t["wall_s"]==(b-a)/1e9
          and t["elapsed_s"]==d/1e9,"clock")
    staged=dict(fresh)
    outcome=C["response"](n,i,start["pin"],row,p["fixtures"],ctx,refs,staged)
    end=(row["entry_offset_ns"]+row["done_ns"])/1e9
    proc=api["process"](t,["service",JOBS[i]],p["build"]["binary"],end)
    check(proc["power"]=="AC Power","power")
    check(type(rec["exit_poll"]) is bool and proc["samples"]>=2 and
          proc["missed_polls"]==proc["possible_exit_polls"]==int(rec["exit_poll"]),"sampling")
    times=[0]+[s["seconds"] for s in t["samples"]]+t["missed"]+[proc["elapsed_s"]]
    check(max(y-x for x,y in zip(times,times[1:]))<=1.5 and
          (not rec["exit_poll"] or times[-1]-times[-2]<.5),"sampling")
    check(proc["sampled_below_12_gib"],"peak")
    fresh.update(staged)
    return dict(outcome,action=JOBS[i],elapsed_s=proc["elapsed_s"],sampled_peak_bytes=proc["sampled_peak_bytes"],
                peak_mlx_bytes=row["peak_mlx_bytes"])


def inspect(folder,pin,parents,ctx,short):
    p,refs=registered(folder,pin,parents,ctx,short)
    files={"plan.json":pin}
    def take(name):
        raw=bounded(folder/name)
        files[name]=digest(raw)
        obj=parse(raw)
        check(raw==encode(obj),"noncanonical record")
        return obj
    same(take("started"),dict(pin=pin),"supervision")
    terminal=take("terminal.json")
    count,reason=terminal["verified"],terminal["reason"]
    check(type(count) is int and 0<=count<=len(JOBS) and
          ((reason=="" and count==len(JOBS)) or reason in FAIL),"terminal")
    extra={}
    if reason:
        guard=terminal["failed_guard"]
        v,loads=guard["sampled_peak_bytes"],guard["gpu_busy_pct"]
        check(set(guard)=={"sampled_peak_bytes","gpu_busy_pct"} and type(v) is int and v>=0
              and type(loads) is list and len(loads)<=3
              and all(x is None or (type(x) is int and 0<=x<=100) for x in loads),"guard")
        extra["failed_guard"]=guard
    fresh,results,previous,last={},[],pin,0
    for i in range(count+int(bool(reason) and count<len(JOBS))):
        name=f"{i:02}"
        start=F["marker"](pin,i,previous)
        same(take(name+".started"),start,"attempt order")
        if i==count:
            previous=files[name+".started"]
            break
        rec=take(name+".json")
        results.append(verify_record(p,i,rec,start,ctx,refs,fresh,last))
        previous,last=files[name+".json"],rec["ended_ns"]
    same(terminal,dict(pin=pin,verified=count,reason=reason,cleaned=reason!="cleanup",
                       previous=previous,**extra),"terminal")
    check(set(files)=={x.name for x in folder.iterdir()},"unexpected record")
    report=dict(schema=1,profile=p["profile"],size=p["size"],pin=pin,evidence=digest(encode(files)),
                complete=not reason,terminal=terminal,fit=p["fit"],short=p["short"],jobs=results,
                forced_ids=sum(r["forced_ids"] for r in results),
                fresh_agent_quality={r["action"]:r["scores"] for r in results[:4]},
                agent_quality_failures=[r["action"] for r in results[:4] if
                                       not all(s["exact"] and s["stopped"] for s in r["scores"].values())],
                chat_quality_assessed=False,timing_eligible=False,release_qualified=False)
    return p,files,report


def replay(folder,pin,evidence,tokenizer,fit8,fit32,short=None):
    ctx=F["context"](tokenizer)
    report=inspect(Path(folder),pin,prerequisite(fit8,fit32,ctx),ctx,short)[2]
    check(report["evidence"]==evidence,"evidence")
    return report


def seal(args,parents,ctx):
    _,files,report=inspect(args.folder,args.pin,parents,ctx,args.short)
    check(args.folder.resolve() not in args.out.resolve().parents,"unsafe export")
    args.out.mkdir(parents=True,mode=0o700,exist_ok=False)
    for name,h in files.items():
        with (args.out/name).open("xb") as f:
            f.write(bounded(args.folder/name,h))
    same(inspect(args.out,args.pin,parents,ctx,args.short)[2],report,"copy changed")
    return report


def preflight(args,p,ctx):
    same(live(args.base,args.binary),p["build"],"source")
    bounded(args.fixtures/"manifest.json",p["manifest"])
    for key in ("baseline","edit_at","agent_a","agent_b"):
        case=ctx[1][p["size"],key]
        bounded(args.fixtures/case["path"],case["sha256"])
    same(reg["inspect"](args.model,args.binary),p["assets"],"checkpoint")


def environment(model,scratch,i,pin):
    # Reuse the fit collector's minimal environment and exact per-operation flags.
    env=F["launch_env"](model,scratch,{5:1,6:4,7:5,8:2,9:3}.get(i,0))
    env.update(OS_PROJECT_RESTORE_SERVICE="1",OS_PROJECT_SERVICE_PLAN=pin)
    return env


def capture(args,p,i,link,base,scratch,key):
    n=p["size"]
    command=[args.binary.resolve(),args.fixtures.resolve(),str(n),"service",C["label"](n,i),JOBS[i]]
    env=environment(args.model,scratch,i,args.pin)
    loads=[]
    for _ in range(3 if i else 1):
        F["resources"](base)
        loads.append(F["before"]())
        gpu=loads[-1].get("gpu_busy_pct")
        args.guard["gpu_busy_pct"].append(gpu if type(gpu) is int and 0<=gpu<=100 else None)
        if type(gpu) is int and 0<=gpu<=15:
            break
    F["idle"](loads,i)
    free=min(shutil.disk_usage(f).free for f in (args.folder,scratch.parent))
    check(free>p["min_free_bytes"],"headroom")
    trace=dict(command=["service",JOBS[i]],binary_sha256=p["build"]["binary"],attempted=0,
               samples=[],missed=[],sampled_peak_bytes=0,power_start="AC Power")
    exit_poll=False
    with tempfile.TemporaryFile(dir=scratch.parent) as out:
        F["resources"](base)
        wall,spawn=time.time_ns(),time.monotonic_ns()
        with subprocess.Popen(command,env=env,stdin=subprocess.PIPE,stdout=out,stderr=subprocess.DEVNULL) as child:
            try:
                if i>=5:
                    child.stdin.write(key)
                child.stdin.close()
                while child.poll() is None:
                    try:
                        child.wait(timeout=.75)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    F["resources"](base)
                    check(shutil.disk_usage(scratch.parent).free>F["FREE"],"headroom")
                    check(time.monotonic_ns()-spawn<F["TTL"]*10**9,"timeout")
                    trace["attempted"]+=1
                    try:
                        sample=driver["observe"](child.pid,spawn/1e9)
                    except (OSError,ValueError,KeyError,subprocess.SubprocessError):
                        trace["missed"].append(round((time.monotonic_ns()-spawn)/1e9,6))
                        printed=os.pread(out.fileno(),65536,0)
                        check(printed and child.wait(timeout=.25)==0 and
                              printed==os.pread(out.fileno(),65536,0),"sampling")
                        exit_poll=True
                        break
                    trace["samples"].append(sample)
                    peak=max(trace["sampled_peak_bytes"],api["estimate"](sample))
                    args.guard["sampled_peak_bytes"]=peak
                    check(peak<F["LIMIT"],"peak")
                    trace["sampled_peak_bytes"]=peak
                check(child.returncode==0,"child")
            except BaseException:
                if child.poll() is None:
                    child.kill()
                child.wait()
                raise
        finish,ended=time.monotonic_ns(),time.time_ns()
        F["resources"](base)
        trace.update(power_end="AC Power",swapouts=0,elapsed_s=(finish-spawn)/1e9,wall_s=(ended-wall)/1e9)
        check(0<os.fstat(out.fileno()).st_size<65536,"reply")
        raw=os.pread(out.fileno(),65536,0)
    check(raw.endswith(b"\n") and raw.count(b"\n")==1,"reply")
    row=parse(raw)
    entry=row.pop("entry_ns")
    check(C["clock"](entry) and spawn<entry<finish and "entry_offset_ns" not in row,"clock")
    row["entry_offset_ns"]=entry-spawn
    return dict(start=link,row=row,trace=trace,loads=loads,exit_poll=exit_poll,started_ns=wall,
                ended_ns=ended,elapsed_ns=finish-spawn,free_bytes=free,
                archive_bytes=0 if i<5 else F["layout"](n,1)["archive_write_bytes"])


def supervise(args,parents,ctx):
    folder,pin=args.folder,args.pin
    check(all(os.environ.get(k)=="1" for k in F["GUARDS"]) and not any(k in os.environ for k in
          ("OS_PROJECT_RESTORE_FIT","OS_RESEARCH_ARCHIVE","OS_PROBE_TIMING_ONLY",
           "OS_PROJECT_RESTORE_SERVICE","OS_PROJECT_SERVICE_PLAN")),"preflight")
    p,refs=registered(folder,pin,parents,ctx,args.short)
    n=p["size"]
    check(not folder.stat().st_mode&0o077 and {f.name for f in folder.iterdir()}=={"plan.json"},
          "new private registration required")
    put(folder/"started",dict(pin=pin))
    previous,count,last,reason,phase=pin,0,0,"","storage"
    temp,key,fresh=None,bytearray(),{}
    try:
        for i in range(len(JOBS)):
            args.guard=dict(sampled_peak_bytes=0,gpu_busy_pct=[])
            link=F["marker"](pin,i,previous)
            put(folder/f"{i:02}.started",link)
            previous=digest(encode(link))
            phase="preflight"
            if not i:
                check(driver["platform"]()==p["platform"],"preflight")
                base=driver["system_swaps"]()
                temp=tempfile.TemporaryDirectory(prefix="restore-service-")
                scratch=Path(temp.name).resolve()/"synthetic"
                key=bytearray(os.urandom(32))
            F["resources"](base)
            phase="checkpoint"
            preflight(args,p,ctx)
            if i>5:
                check(F["archive_stamp"](scratch,n)==saved,"archive")
            phase="child"
            rec=capture(args,p,i,link,base,scratch,key)
            phase="archive"
            if i==5:
                saved=F["archive_stamp"](scratch,n)
            elif i>5:
                check(F["archive_stamp"](scratch,n)==saved,"archive")
            phase="verification"
            verify_record(p,i,rec,link,ctx,refs,fresh,last)
            phase="storage"
            put(folder/f"{i:02}.json",rec)
            previous,last,count=digest(encode(rec)),rec["ended_ns"],i+1
        phase="postflight"
        preflight(args,p,ctx)
        F["resources"](base)
    except BaseException as exc:
        message=str(exc).split(" ",1)[0]
        reason="interrupt" if isinstance(exc,(KeyboardInterrupt,SystemExit)) else (
            message if message in FAIL else phase)
    finally:
        key[:]=bytes(len(key))
        if temp:
            try:
                temp.cleanup()
                check(not Path(temp.name).exists(),"cleanup")
            except BaseException:
                reason="cleanup"
    failure=dict(failed_guard=args.guard) if reason else {}
    put(folder/"terminal.json",dict(pin=pin,verified=count,previous=previous,reason=reason,
                                    cleaned=reason!="cleanup",**failure))
    return inspect(folder,pin,parents,ctx,args.short)[2]


def main():
    os.umask(0o077)
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    for name in ("init","run","seal","replay"):
        a=sub.add_parser(name)
        a.add_argument("folder",type=Path)
        a.add_argument("--tokenizer",type=Path,required=True)
        for opt in ("--fit8","--fit32","--short"):
            a.add_argument(opt,nargs=3,metavar=("DATA","PIN","EVIDENCE"),required=opt!="--short")
        if name in ("init","run"):
            a.add_argument("--base",type=Path,required=True)
            a.add_argument("--binary",type=Path,required=True)
            a.add_argument("--reviewed-fit",action="store_true",required=True)
        if name!="init":
            a.add_argument("--pin",required=True)
        if name=="init":
            a.add_argument("--size",type=int,choices=C["SHAPES"],required=True)
        if name=="run":
            a.add_argument("--fixtures",type=Path,required=True)
        if name=="seal":
            a.add_argument("--out",type=Path,required=True)
        if name=="replay":
            a.add_argument("--evidence",required=True)
    args=cli.parse_args()
    ctx=F["context"](args.tokenizer)
    parents=prerequisite(args.fit8,args.fit32,ctx)
    if args.mode=="init":
        C["controls"](args.size,ctx)
        p=plan(args.size,live(args.base,args.binary),parents,ctx,args.short)
        args.folder.mkdir(parents=True,mode=0o700,exist_ok=False)
        put(args.folder/"plan.json",p)
        print(digest(encode(p)))
        return
    if args.mode=="run":
        args.model=Path(os.environ["OSCILLA_MODEL_DIR"])
        def abort(*_):
            raise KeyboardInterrupt
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,abort)
        report=supervise(args,parents,ctx)
    elif args.mode=="seal":
        report=seal(args,parents,ctx)
    else:
        report=inspect(args.folder,args.pin,parents,ctx,args.short)[2]
        check(report["evidence"]==args.evidence,"wrong seal")
    print(encode(report).decode(),end="")
    if args.mode=="run" and not report["complete"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("service rejected. Check prerequisites, registration and terminal receipt.") from None
