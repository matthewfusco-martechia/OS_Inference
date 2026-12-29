"""One supervised, opt-in synthetic restore pilot. Only 'run' can start a child."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
import shutil
import signal
import stat
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V9 = {8192:"6e2a14047349c3db3c71a5b6d964d284ca1ef9405db7461cf99486e9409f5ba1",
      32704:"c8104c34d06fadb6b5c11c9dd15590825dc15c5f07118fc1ab819af22815bca9"}
GENERATOR = "79a9ac6693f2ddf7dbce61f44093211b32c9ebc39320e9643341dcaa2f5276ca"
STAGE = "9f82f55a507137f002ad188cb8d3ae5be4d1bc362d9e93bdc2721270e622de76"
ROW, LIMIT, FREE, TTL = 46080, 12 << 30, 10 << 30, 640
JOBS = [("fresh","edit_at",False),("save","baseline",False),
        ("restored","edit_at",False),("restored","edit_at",True),
        ("restored","baseline",False),("restored","baseline",True)]
ARCHIVED = (4,0,3,3,1,1)
GUARDS = ("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")
FAIL = {"source","fixture","checkpoint","power","swap","headroom","busy","timeout","child",
        "peak","sampling","archive","reply","identity","ledger","verification","interrupt","cleanup",
        "clock","preflight","postflight","storage"}
TRACE = set(("binary_sha256 command power_start power_end elapsed_s wall_s swapouts samples "
             "attempted missed sampled_peak_bytes").split())


def load(path, expected):
    if path.resolve(strict=True)!=path or sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("helper identity")
    return runpy.run_path(str(path))


g = load(HERE.parent/"ProjectG32Check/g32.py","1610d2d84391af27cda3c573caee89820517a448c982afac1802c9f54abc803c")
lib = g["library"](ROOT)
before = runpy.run_path(str(ROOT/"scripts/compare.py"))["pre_run_load"]  # included in library pins
api, reg, driver, work, verify = (lib[k] for k in ("classic","reg","driver","work","verify"))
parse, positive, fields = (lib[k] for k in ("parse","positive","fields"))
check, digest, encode, bounded = (g[k] for k in ("check","digest","encode","bounded"))
pitch = api["pitch"]


def stager():
    return load(HERE.parent/"ProjectRestoreFit/stage.py",GENERATOR)


def put(path,obj):
    with path.open("xb") as f:
        f.write(encode(obj))
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def same(a,b,why):
    check(encode(a)==encode(b),why)


def label(n,i):
    return f"{n}-fit-{i:02}"


def layout(n,i):
    """One new reader per call. Mapping pitch is rounded, archive payload is not."""
    width, cap, edit = {8192:(2048,6144,4096),32704:(2044,30660,16352)}[n]
    mode,case,fit = JOBS[i]
    k = edit if case=="edit_at" else cap
    chunks = k//width
    public = pitch(k if fit else cap)
    tail = pitch(n+64-k)
    extra = (chunks+int(k<cap))*60 if fit else 0
    transferred = 52 + chunks*(width*ROW+1180) + 60*int(k<cap) + extra
    if mode=="fresh":
        return dict(allocated_bytes=pitch(n+64+1024)*ROW)
    values = dict(allocated_bytes=(tail+public)*ROW, shared_tokens=k, prefix_used=k,
                  shared_bytes=k*ROW, current_private_bytes=(n+63-k)*ROW, private_bytes=(n+63-k)*ROW)
    if mode=="save":
        return dict(values,archive_write_bytes=transferred)
    if fit:
        values.update(fit_read_bytes=extra,fit_rows=k)
    return dict(values,restored_tokens=k,archive_read_bytes=transferred)


def controls(n,ctx):
    """Only v9 controls[0] and restart[0,1,3,4]. No general evidence discovery."""
    tok, index = ctx
    base = ROOT/f"docs/prefill/project-cycle/evidence/v9-{n}"
    book = parse(bounded(base/"project.json",V9[n]))
    check(digest(encode(book["files"]))==book["evidence_sha256"] and
          book["manifest_sha256"]==verify["MANIFEST_PIN"],"parent receipt")
    def read(name):
        return bounded(base/name,book["files"][name])
    selected = {}
    for phase,indices in (("controls",[0]),("restart",[0,1,3,4])):
        stem = f"{n}-{phase}"
        data = parse(read(stem+"/plan.json"))
        fields(data,phase,size=n,phase=phase,platform=api["HOST"],binary_sha256=book["binary_sha256"],
               manifest_sha256=verify["MANIFEST_PIN"],model=reg["PROFILE"],driver_sha256=api["DRIVER"],
               schedule=api["PHASES"][phase])
        rows = read(stem+"/results.jsonl").splitlines()
        for j in indices:
            row = parse(rows[j])
            tag = f"{stem}-{j:02}"
            spec = data["schedule"][j]
            end,score = api["request"](row,tag,0,spec,n,None,{},index,tok)
            trace = parse(read(stem+"/"+tag+".trace.json"))
            api["process"](trace,spec,book["binary_sha256"],end)
            same(score,book["lengths"][str(n)]["fresh_quality"][spec[1]],"reference score")
            check(score["exact"] and score["stopped"] and all(score["correct"].values())
                  and not score["foreign_anywhere"],"unsafe reference")
            selected[-1 if phase=="controls" else j] = row
    for i,ref in enumerate(ARCHIVED):
        a = selected[ref]
        b = selected[4 if JOBS[i][1]=="edit_at" else -1]
        fields(a,"reference",**{k:b[k] for k in ("case","prompt_sha256","ids","cache_sha256","cache_bytes")})
        if not JOBS[i][2]:
            fields(a,"reference geometry",**layout(n,i))
    check(selected[-1]["ids"]!=selected[4]["ids"] and
          selected[-1]["cache_sha256"]!=selected[4]["cache_sha256"],"ineffective edit")
    return selected


def context(tokenizer):
    tok = work["tokenizer"](Path(tokenizer))
    return tok,verify["fixture"](tok,work["FROZEN"])


def validate_row(n,i,row,ctx,refs):
    mode,case,fit = JOBS[i]
    prior = refs[ARCHIVED[i]]
    fields(row,"identity",**{k:prior[k] for k in ("case","prompt_sha256","ids","cache_sha256","cache_bytes")})
    fields(row,"ledger",**layout(n,i))
    original = dict(row)
    if fit:
        check(positive(original["fit_s"]) and original["fit_s"]<=original["restore_s"],"ledger")
        # The pinned classic validator expects the original over-allocation and one scan.
        # Undo only the *already verified* two byte differences on a throwaway copy.
        original["archive_read_bytes"] -= original.pop("fit_read_bytes")
        original["allocated_bytes"] += (pitch(ctx[1][n,case]["project_tokens"])-pitch(original.pop("fit_rows")))*ROW
        del original["fit_s"]
    fields(original,"v9",**{k:v for k,v in prior.items()
           if not k.endswith("_s") and k not in ("run","peak_mlx_bytes")})
    end,score = api["request"](original,label(n,i),0,[mode,case],n,None,{},ctx[1],ctx[0])
    check(score["exact"] and score["stopped"] and all(score["correct"].values())
          and not score["foreign_anywhere"],"reply")
    check(row["peak_mlx_bytes"]<LIMIT,"peak")
    return end,score


def idle(readings,i):
    check(type(readings) is list and 1<=len(readings)<=(3 if i else 1),"busy")
    for j,v in enumerate(readings):
        check(set(v)=={"cpu_idle_pct","gpu_busy_pct"} and type(v["cpu_idle_pct"]) is list
              and len(v["cpu_idle_pct"])==2 and
              all(type(x) is int and 0<=x<=100 for x in [*v["cpu_idle_pct"],v["gpu_busy_pct"]])
              and (v["gpu_busy_pct"]<=15)==(j==len(readings)-1),"busy")


def verify_record(p,i,record,start,ctx,refs,last):
    n = p["size"]
    check(set(record)=={"start","row","trace","loads","exit_poll","started_ns","ended_ns",
                        "elapsed_ns","free_bytes","archive_bytes"},"record fields")
    same(record["start"],start,"launch link")
    row,trace = record["row"],record["trace"]
    fields(record,"archive",archive_bytes=0 if i==0 else layout(n,1)["archive_write_bytes"])
    check(type(record["free_bytes"]) is int and record["free_bytes"]>p["min_free_bytes"],"headroom")
    idle(record["loads"],i)
    end,score = validate_row(n,i,row,ctx,refs)
    check(set(trace)==TRACE,"trace fields")
    proc = api["process"](trace,list(JOBS[i][:2]),p["build"]["binary"],end)
    a,b,d = (record[k] for k in ("started_ns","ended_ns","elapsed_ns"))
    check(all(type(x) is int and x>0 for x in (a,b,d)) and last<a<b and
          d<=TTL*10**9 and trace["wall_s"]==(b-a)/1e9 and trace["elapsed_s"]==d/1e9,"clock")
    check(proc["power"]=="AC Power","power")
    check(type(record["exit_poll"]) is bool and proc["samples"]>=2 and
          proc["missed_polls"]==proc["possible_exit_polls"]==int(record["exit_poll"]),"sampling")
    times = [0]+[s["seconds"] for s in trace["samples"]]+trace["missed"]+[proc["elapsed_s"]]
    check(max(y-x for x,y in zip(times,times[1:]))<=1.5 and
          (not record["exit_poll"] or times[-1]-times[-2]<.5),"sampling")
    check(proc["sampled_below_12_gib"],"peak")
    return dict(proc,started_ns=a,ended_ns=b,elapsed_ns=d,peak_mlx_bytes=row["peak_mlx_bytes"],
                quality=score,loads=record["loads"],archive_bytes=record["archive_bytes"],
                free_bytes=record["free_bytes"],fit=JOBS[i][2],reference=refs[ARCHIVED[i]]["run"])


def plan(n,stage,build,short,ctx):
    check(type(n) is int and n in V9,"size")
    s = stager()
    check(digest(encode(stage))==STAGE,"source")
    s["validate_stage"](stage)
    s["validate_build"](build,stage)
    link = None
    if n==32704:
        check(short and len(short)==3,"reviewed short trial required")
        data,pin,stamp = short
        short_plan,_,review = inspect_records(Path(data),pin,None,ctx)
        check(review["size"]==8192 and review["complete"] and review["evidence"]==stamp,"invalid short trial")
        same(short_plan["build"],build,"different short trial build")
        link = dict(pin=pin,evidence=stamp)
    else:
        check(short is None,"unexpected prerequisite")
    return dict(schema=1,profile="v9-fit-serial",size=n,stage=stage,build=build,short=link,
                collector=digest(bounded(HERE/"study.py")),parent=V9[n],platform=api["HOST"],
                assets=reg["registration"](build["binary"]),jobs=JOBS,
                min_free_bytes=FREE+layout(n,1)["archive_write_bytes"],sample_limit=LIMIT,
                max_gpu_pct=15,timeout_s=TTL,max_gap_s=1.5)


def registered(folder,pin,short,ctx):
    check(not folder.is_symlink() and type(pin) is str,"registration")
    raw = bounded(folder/"plan.json",pin)
    p = parse(raw)
    check(encode(plan(p["size"],p["stage"],p["build"],short,ctx))==raw,"wrong plan")
    return p,controls(p["size"],ctx)


def marker(pin,i,previous):
    return dict(pin=pin,index=i,previous=previous)


def inspect_records(folder,pin,short,ctx):
    p,refs = registered(folder,pin,short,ctx)
    n = p["size"]
    files = {"plan.json":pin}
    def take(name):
        raw = bounded(folder/name)
        files[name] = digest(raw)
        parsed = parse(raw)
        check(raw==encode(parsed),"noncanonical record")
        return parsed
    same(take("started"),dict(pin=pin),"no supervision")
    terminal = take("terminal.json")
    count,reason = terminal["verified"],terminal["reason"]
    check(type(count) is int and 0<=count<=6 and
          ((not reason and reason=="" and count==6) or reason in FAIL),"invalid completion")
    failure = {}
    if reason:
        guard = terminal["failed_guard"]
        peak,loads = guard["sampled_peak_bytes"],guard["gpu_busy_pct"]
        check(set(guard)=={"sampled_peak_bytes","gpu_busy_pct"} and type(peak) is int and peak>=0
              and type(loads) is list and len(loads)<=3 and
              all(x is None or type(x) is int and 0<=x<=100 for x in loads),"failure observations")
        failure = dict(failed_guard=guard)
    same(terminal,dict(pin=pin,verified=count,reason=reason,cleaned=reason!="cleanup",
                       previous=terminal["previous"],**failure),"invalid terminal")
    rows,procs,previous,last = [],[],pin,0
    for i in range(count+int(bool(reason) and count<6)):
        start = marker(pin,i,previous)
        key = f"{i:02}"
        same(take(key+".started"),start,"wrong attempt")
        if i==count:
            previous = files[key+".started"]
            break
        rec = take(key+".json")
        procs.append(verify_record(p,i,rec,start,ctx,refs,last))
        rows.append(rec["row"])
        last,previous = rec["ended_ns"],files[key+".json"]
    check(terminal["previous"]==previous and set(files)=={f.name for f in folder.iterdir()},
          "broken chain, skipped or extra records")
    comparisons = {}
    for i in (2,4):
        if i+1>=count:
            continue
        stock,fit = rows[i:i+2]
        saved = stock["allocated_bytes"]-fit["allocated_bytes"]
        check(saved==(0 if i==4 else {8192:90,32704:630}[n]<<20),"unexpected saving")
        comparisons[stock["case"]] = dict(allocated_bytes_saved=saved,
            extra_read_bytes=fit["archive_read_bytes"]-stock["archive_read_bytes"],
            fit_scan_in_restore_s=fit["fit_s"],restored_rows=fit["restored_tokens"],
            stock_exit_s=procs[i]["elapsed_s"],fit_exit_s=procs[i+1]["elapsed_s"])
    report = dict(pin=pin,evidence=digest(encode(files)),size=n,complete=not reason,
        status="failed" if reason else "complete",terminal=terminal,short=p["short"],
        binary=p["build"]["binary"],v9=V9[n],rows=rows,processes=procs,comparisons=comparisons,
        verified_predictions=64*count,verified_active_caches=count,
        verified_process_wall_s=sum(x["wall_s"] for x in procs),
        sampled_peak_bytes=max((x["sampled_peak_bytes"] for x in procs),default=None),
        timing_eligible=False,release_qualified=False)
    return p,files,report


def replay(folder,pin,evidence,tokenizer,short=None):
    report = inspect_records(Path(folder),pin,short,context(tokenizer))[2]
    check(evidence==report["evidence"],"evidence mismatch")
    return report


def seal(folder,pin,out,tokenizer,short=None):
    folder,out = Path(folder),Path(out)
    ctx = context(tokenizer)
    _,files,report = inspect_records(folder,pin,short,ctx)
    check(folder.resolve() not in out.resolve().parents,"unsafe export")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,h in files.items():
        with (out/name).open("xb") as f:
            f.write(bounded(folder/name,h))
    same(report,inspect_records(out,pin,short,ctx)[2],"copy differs")
    return report


def live(base,binary):
    b = Path(os.path.abspath(binary))
    slot = b.parents[3]
    check(b==slot/".build/project/fit/project-probe" and b.resolve(strict=True)==b,"source")
    s = stager()
    stage = s["check"](base.resolve(),slot)
    build = s["build_receipt"](base.resolve(),slot)
    check(driver["file_hash"](b)==build["binary"],"source")
    return stage,build


def safe_inputs(args,p,ctx):
    same(live(args.base,args.binary),(p["stage"],p["build"]),"source")
    fixtures = args.fixtures
    bounded(fixtures/"manifest.json",verify["MANIFEST_PIN"])
    for name in ("edit_at","baseline"):
        case = ctx[1][p["size"],name]
        bounded(fixtures/case["path"],case["sha256"])
    same(reg["inspect"](args.model,args.binary),p["assets"],"checkpoint")


def archive_stamp(scratch,n):
    def stamp(path):
        st = path.lstat()
        check(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_uid==os.geteuid()
              and not st.st_mode&0o077,"archive")
        return reg["stamp"](st)
    entries = list(scratch.iterdir())
    check(len(entries)==2 and not scratch.lstat().st_mode&0o077 and not scratch.is_symlink(),"archive")
    lock = scratch/".oscilla-prefix-v1.writer"
    check(lock in entries and lock.stat().st_size==0,"archive")
    entries.remove(lock)
    check(entries[0].suffix==".prefix","archive")
    info = stamp(entries[0])
    check(info[2]==layout(n,1)["archive_write_bytes"],"archive")
    return info


def resources(base):
    check(driver["power"]()=="AC Power","power")
    check(driver["system_swaps"]()==base,"swap")


def launch_env(model,scratch,i):
    env = {k:v for k,v in os.environ.items() if k in ("TMPDIR","HOME","LANG","PATH",*GUARDS)}
    env.update(OSCILLA_MODEL_DIR=str(model.resolve()),HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    if i:
        env["OS_RESEARCH_ARCHIVE"] = str(scratch)
    if JOBS[i][2]:
        env["OS_PROJECT_RESTORE_FIT"] = "1"
    return env


def capture(args,p,i,link,base,scratch,key):
    n = p["size"]
    spec = list(JOBS[i][:2])
    command = [args.binary.resolve(),args.fixtures.resolve(),str(n),spec[0],label(n,i),spec[1]]
    env = launch_env(args.model,scratch,i)
    loads = []
    for _ in range(3 if i else 1):
        resources(base)
        loads.append(before())
        gpu = loads[-1].get("gpu_busy_pct")
        args.guard["gpu_busy_pct"].append(gpu if type(gpu) is int and 0<=gpu<=100 else None)
        if type(gpu) is int and 0<=gpu<=15:
            break
    idle(loads,i)
    free = min(shutil.disk_usage(f).free for f in (args.folder,scratch.parent))
    check(free>p["min_free_bytes"],"headroom")
    trace = dict(command=spec,binary_sha256=p["build"]["binary"],attempted=0,samples=[],
                 missed=[],sampled_peak_bytes=0,power_start="AC Power")
    exit_poll = False
    with tempfile.TemporaryFile(dir=scratch.parent) as out:
        resources(base)
        wall,spawn = time.time_ns(),time.monotonic_ns()
        with subprocess.Popen(command,env=env,stdin=subprocess.PIPE,stdout=out,stderr=subprocess.DEVNULL) as child:
            try:
                if i:
                    child.stdin.write(key)
                child.stdin.close()
                while child.poll() is None:
                    try:
                        child.wait(timeout=.75)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    resources(base)
                    check(shutil.disk_usage(scratch.parent).free>FREE,"headroom")
                    check(time.monotonic_ns()-spawn<TTL*10**9,"timeout")
                    trace["attempted"] += 1
                    try:
                        s = driver["observe"](child.pid,spawn/1e9)
                    except (OSError,ValueError,KeyError,subprocess.SubprocessError):
                        trace["missed"].append(round((time.monotonic_ns()-spawn)/1e9,6))
                        printed = os.pread(out.fileno(),65536,0)
                        check(printed and child.wait(timeout=.25)==0 and
                              printed==os.pread(out.fileno(),65536,0),"sampling")
                        exit_poll = True
                        break
                    trace["samples"].append(s)
                    peak = max(trace["sampled_peak_bytes"],api["estimate"](s))
                    args.guard["sampled_peak_bytes"] = peak
                    check(peak<LIMIT,"peak")
                    trace["sampled_peak_bytes"] = peak
                check(child.returncode==0,"child")
            except BaseException:
                if child.poll() is None:
                    child.kill()
                raise
        finish,ended = time.monotonic_ns(),time.time_ns()
        resources(base)
        trace.update(power_end="AC Power",swapouts=0,elapsed_s=(finish-spawn)/1e9,wall_s=(ended-wall)/1e9)
        check(0<os.fstat(out.fileno()).st_size<65536,"reply")
        raw = os.pread(out.fileno(),65536,0)
    check(raw.endswith(b"\n") and raw.count(b"\n")==1,"reply")
    row = parse(raw)
    clock,entry = row.pop("clock_ns"),row.pop("entry_ns")
    check(type(clock) is type(entry) is int and spawn<entry<=clock<=finish and
          not {"entry_from_spawn_s","request_from_spawn_s","spawn_visible_s"}&set(row),"clock")
    row.update(entry_from_spawn_s=(entry-spawn)/1e9,request_from_spawn_s=(clock-spawn)/1e9,
               spawn_visible_s=(clock-spawn)/1e9+row["visible_s"])
    return dict(start=link,row=row,trace=trace,loads=loads,exit_poll=exit_poll,started_ns=wall,
                ended_ns=ended,elapsed_ns=finish-spawn,free_bytes=free,
                archive_bytes=0 if i==0 else layout(n,1)["archive_write_bytes"])


def supervise(args,ctx):
    folder,pin = args.folder,args.pin
    check(all(os.environ.get(k)=="1" for k in GUARDS) and not any(k in os.environ for k in
          ("OS_PROJECT_RESTORE_FIT","OS_RESEARCH_ARCHIVE","OS_PROBE_TIMING_ONLY")),"preflight")
    p,refs = registered(folder,pin,args.short,ctx)
    n = p["size"]
    check(not folder.stat().st_mode&0o077 and {f.name for f in folder.iterdir()}=={"plan.json"},
          "new private registration required")
    put(folder/"started",dict(pin=pin))
    previous,count,last,reason,phase = pin,0,0,"","storage"
    temp, key = None, bytearray()
    try:
        for i in range(len(JOBS)):
            args.guard = dict(sampled_peak_bytes=0,gpu_busy_pct=[])
            link = marker(pin,i,previous)
            put(folder/f"{i:02}.started",link)
            previous = digest(encode(link))
            phase = "preflight"
            if not i:
                check(driver["platform"]()==p["platform"],"preflight")
                base = driver["system_swaps"]()
                temp = tempfile.TemporaryDirectory(prefix="restore-fit-")
                scratch = Path(temp.name).resolve()/"synthetic"
                key = bytearray(os.urandom(32))
            resources(base)
            phase = "checkpoint"
            safe_inputs(args,p,ctx)
            if i>1:
                check(archive_stamp(scratch,n)==saved,"archive")
            phase = "child"
            rec = capture(args,p,i,link,base,scratch,key)
            phase = "archive"
            if i==1:
                saved = archive_stamp(scratch,n)
            elif i>1:
                check(archive_stamp(scratch,n)==saved,"archive")
            phase = "verification"
            proc = verify_record(p,i,rec,link,ctx,refs,last)
            phase = "storage"
            put(folder/f"{i:02}.json",rec)
            previous,last,count = digest(encode(rec)),proc["ended_ns"],i+1
        phase = "postflight"
        safe_inputs(args,p,ctx)
        resources(base)
    except BaseException as exc:
        msg = str(exc).split(" ",1)[0]
        reason = "interrupt" if isinstance(exc,(KeyboardInterrupt,SystemExit)) else (
            msg if msg in FAIL else phase)
    finally:
        key[:] = bytes(len(key))
        if temp:
            try:
                temp.cleanup()
                check(not Path(temp.name).exists(),"cleanup")
            except BaseException:
                reason = "cleanup"
    failure = dict(failed_guard=args.guard) if reason else {}
    put(folder/"terminal.json",dict(pin=pin,verified=count,previous=previous,reason=reason,
                                    cleaned=reason!="cleanup",**failure))
    return inspect_records(folder,pin,args.short,ctx)[2]


def main():
    os.umask(0o077)
    a = ArgumentParser(description=__doc__)
    modes = a.add_subparsers(dest="mode",required=True)
    for op in ("init","run","seal","replay"):
        p = modes.add_parser(op)
        p.add_argument("folder",type=Path)
        p.add_argument("--tokenizer",type=Path,required=op!="run")
        p.add_argument("--short",nargs=3,metavar=("DATA","PIN","SHA"))
        if op=="init":
            p.add_argument("--size",type=int,required=True,choices=V9)
        else:
            p.add_argument("--pin",required=True)
        if op in ("run","init"):
            p.add_argument("--base",type=Path,required=True)
            p.add_argument("--binary",type=Path,required=True)
        if op=="run":
            p.add_argument("--fixtures",type=Path,required=True)
        if op=="seal":
            p.add_argument("--out",type=Path,required=True)
        if op=="replay":
            p.add_argument("--evidence",required=True)
    args = a.parse_args()
    if args.mode=="init":
        ctx = context(args.tokenizer)
        controls(args.size,ctx)
        data = plan(args.size,*live(args.base,args.binary),args.short,ctx)
        args.folder.mkdir(mode=0o700,parents=True,exist_ok=False)
        put(args.folder/"plan.json",data)
        print(digest(encode(data)))
        return
    if args.mode=="run":
        args.model = Path(os.environ["OSCILLA_MODEL_DIR"])
        def abort(*_):
            raise KeyboardInterrupt
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,abort)
        result = supervise(args,context(args.tokenizer or args.model/"tokenizer.json"))
    elif args.mode=="seal":
        result = seal(args.folder,args.pin,args.out,args.tokenizer,args.short)
    else:
        result = replay(args.folder,args.pin,args.evidence,args.tokenizer,args.short)
    print(encode(result).decode(),end="")
    if not result["complete"] and args.mode=="run":
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("restore-fit rejected; check registration, prerequisites and terminal receipt") from None
