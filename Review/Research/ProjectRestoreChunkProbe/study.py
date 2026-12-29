"""Single-use 32K synthetic restore probes. Only the run command launches the model."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
import signal
import tempfile
import time


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
CAP = RESEARCH/"ProjectRestoreCapCheck/study.py"
CAP_HASH = "416394dd87d8f354a4ef5400070afdf88da7bd3aec0bb6ffd43a52638a1686d7"
if CAP.is_symlink() or sha256(CAP.read_bytes()).hexdigest() != CAP_HASH:
    raise ValueError("parent")
Q = runpy.run_path(str(CAP))
A, V, C, F, bind, check, same, bounded, parse, encode, digest = (
    Q[k] for k in ("A","V","C","F","bind","check","same","bounded","parse","encode","digest"))
put, driver = A["put"], A["driver"]
N = 32704
INDEX = {
    "fit-8192-01":"2597e8a3a52160fc182ea9b647086432335caae323b477c40ce9d8debd620eb9",
    "fit-32704-01":"c32e4bef2b693c51b9d83b8e164b162bf763bec2ee00e37d2cf00490bfa86e2f",
    "rc-8192-01":"e578c8de1d0b82539eb1c68439ef13c31c8a7d8baaa1551ea3f81a3a101bd33c",
    "rc-32704-01":"35be0132fc24f603a25101901b34755811039f45b706bbd65bbde21ab98074da",
}
MODES = {
    "chunk": ("ChunkMarks","OS_PROJECT_RESTORE_CHUNK_MARKS",9,("off","stock","marks","marks","stock")),
    "tile": ("Tile","OS_RESTORE_TILE",6,("off","stock","full","tail64","tail64","full")),
}
FAIL = Q["FAIL"] | {"witness","projection","probe","registration"}
PROFILE = "synthetic-restore-window-v1"
WITNESS = "80af41172e73203a1d8c70e63ef63b3139ce7ae833acbe599ee4d7285b7d16dc"
PINNED = {
    "chunk":dict(stage="6b797ea10738d697cb4166201dcc2e1f981b797b4ba74b9b8e59aa2acca72cbe",
                 review="8d89de3d6b74ceb8a4753ebeb87f851da78cd0a62255fe863b8a859c64ce4c1d"),
    "tile":dict(stage="8d561660d453e5c3652da3846f513129c84356f188b94bdd116c53de254af6cb",
                review="d69d7a62a90eca099951a58a55ca551e4e79dc4a4c0cd1aca7b0d571f4be00b5"),
}


def components(mode):
    check(mode in MODES, "registration")
    source = RESEARCH/("ProjectRestore"+MODES[mode][0])
    paths = {"stage":source/"stage.py", "review":source/"review.py",
             "witness":RESEARCH/"ProjectRestoreWitness/witness.py"}
    hashes = dict(PINNED[mode],witness=WITNESS)
    return hashes, {k:Q["load"](path,hashes[k]) for k,path in paths.items()}


def jobs(mode):
    _,_,job,order = MODES[mode]
    return [dict(index=j,service=job if j else 5,arm=arm) for j,arm in enumerate(order)]


def parents(ctx):
    """Recompute the complete original panel and the five independent fresh controls."""
    panels = {}
    for name,pin in INDEX.items():
        root = Q["DOCUMENTS"]/name
        ix = parse(bounded(root/"index.json",pin))
        meta = ix["study"]
        check(meta["stopped"] is False, "reference")
        data = root/"data"
        check(set(ix["files"])=={path.name for path in data.iterdir()}, "reference")
        for key,h in ix["files"].items():
            bounded(data/key,h)
        bounded(root/"verified.json",ix["report_sha256"])
        panels[name] = (data,meta["pin"],meta["evidence"])
    lineage = Q["prerequisite"](panels["fit-8192-01"],panels["fit-32704-01"],ctx)
    path,pin,stamp = panels["rc-32704-01"]
    p,files,report = Q["inspect"](path,pin,lineage,ctx,panels["rc-8192-01"])
    same(files,ix["files"],"reference")
    same(report,parse(bounded(root/"verified.json",ix["report_sha256"])),"reference")
    check(report["evidence"]==stamp and report["caps_applied"] and report["size"]==N
          and report["forced_ids"]==2048 and report["terminal"]["cleaned"], "reference")
    controls = C["controls"](N,ctx)
    fresh, rows = {}, {}
    for i in (0,1,2,3,4,5,6,9):
        key = f"{i:02}.json"
        rows[i] = parse(bounded(path/key,files[key]))
        if i < 5:
            C["response"](N,i,pin,rows[i]["row"],p["fixtures"],ctx,controls,fresh)
    check(set(fresh)=={"a0","a1","b0","b1","chat"}, "reference")
    return dict(plan=p, controls=controls, rows=rows, fresh=fresh, report=report)


def plan(mode,build,prior,parts):
    hashes,tools = parts
    old = prior["plan"]
    s = tools["stage"]
    s["validate_build"](build)
    same(build["release"],old["build"]["release"],"source")
    same(build["objects"],old["build"]["objects"],"source")
    check(build["binary"]!=old["build"]["binary"],"source")
    # The restored service operation keeps its old index. Only ordinal launch
    # numbers participate in the new attempt and receipt chain.
    return dict(old,profile=PROFILE,mode=mode,jobs=jobs(mode),build=build,
                assets=A["reg"]["registration"](build["binary"]),stages=s["receipt"](),
                collector=digest(bounded(HERE/"study.py")),generator=hashes["stage"],
                components=hashes,cap_collector=CAP_HASH,authenticated_indices=INDEX,
                cap_at_indices=list(range(1,len(jobs(mode)))),
                reference_pin=prior["report"]["pin"],reference_stamp=prior["report"]["evidence"])


def registered(folder,pin,prior):
    check(not folder.is_symlink() and C["sha"](pin),"registration")
    raw = bounded(folder/"plan.json",pin)
    p = parse(raw)
    parts = components(p["mode"])
    check(raw==encode(plan(p["mode"],p["build"],prior,parts)),"registration")
    return p,parts[1]


def verify(p,tools,prior,step,rec,start,ctx,previous,results):
    i,arm = step["service"],step["arm"]
    check(tools["witness"]["witness"](rec,i) is True,"witness")
    original = prior["rows"][i]
    ref = prior["report"]["jobs"][i]
    adapter = tools["review"]
    clean = dict(rec)
    del clean["sweep_ns"]
    if arm == "marks":
        clean["row"] = adapter["strip_marks"](rec["row"],N,i)
    elif arm in ("full","tail64"):
        clean["row"] = adapter["strip_marks"](rec["row"],N,i,arm)
    result = Q["verify_record"](p,i,clean,start,ctx,prior["controls"],dict(prior["fresh"]),previous)
    same(result["match_sha256"],ref["match_sha256"],"reference")
    same(result["scores"],ref["scores"],"reference")
    if arm in ("off","stock"):
        extra = None
    else:
        extra = adapter["analyze"](rec,original)
        if arm in ("full","tail64"):
            check(extra["arm"]==arm and C["sha"](extra["sha256"]) and
                  all(x["probe"]["sha256"]==extra["sha256"] for x in results if x["probe"]),"projection")
    return dict(result,**step,probe=extra,capped_parent_match=True)


def decision(mode,results,complete):
    probes = [r["probe"] for r in results if r["probe"]]
    summary = dict(eligible_for_release=False,quality_gain=False,live_admission=False,
                   timing_eligible=False,chat_quality_assessed=False)
    if mode=="chunk":
        # Only two independent localizations at the last eval justify a split study.
        jointly_final = bool(complete and len(probes)==2 and all(
            x["same_chunk"] and x["peak_chunk"]==x["mlx_first_peak_chunk"]==7 and
            x["peak_ticks"]==x["peak_sweeps"]>0 for x in probes))
        return dict(summary,last_evaluation_reproduced=jointly_final)
    pairs = []
    for a,b in ((0,1),(3,2)):
        if len(probes)>max(a,b):
            x,y = probes[a],probes[b]
            check((x["arm"],y["arm"])==("full","tail64"),"projection")
            pairs.append(dict(order="AB" if a<b else "BA",
                         sampled_saved_bytes=x["sampled_peak_bytes"]-y["sampled_peak_bytes"],
                         allocator_saved_bytes=x["peak_mlx_bytes"]-y["peak_mlx_bytes"],
                         latency_saved_ns=x["chat_first_ns"]-y["chat_first_ns"]))
    return dict(summary,paired=pairs,final_row_confirmed=bool(complete and len(pairs)==2 and
                len({x["sha256"] for x in probes})==1))


def failure(guard,i,reason):
    check(type(guard) is dict and {"sampled_peak_bytes","gpu_busy_pct"}<=set(guard)<=
          {"sampled_peak_bytes","gpu_busy_pct","phases"}, "guard")
    peak,loads = guard["sampled_peak_bytes"],guard["gpu_busy_pct"]
    check(type(peak) is int and 0<=peak<=1<<40 and type(loads) is list and len(loads)<=3
          and all(v is None or type(v) is int and 0<=v<=100 for v in loads), "guard")
    check(not peak or "phases" in guard, "guard")
    if "phases" in guard:
        V["validate"](N,i,guard["phases"],False,peak)
    if reason=="peak":
        check(peak>=F["LIMIT"] or any(max(m["peak"],m["rss_high"])>=F["LIMIT"]
                                      for m in guard.get("phases",{}).get("marks",[])),"guard")


def inspect(folder,pin,prior,ctx,short=None):
    check(short is None,"registration")
    p,tools = registered(folder,pin,prior)
    files = {"plan.json":pin}
    def read(name):
        raw = bounded(folder/name)
        result = parse(raw)
        check(raw==encode(result),"storage")
        files[name] = digest(raw)
        return result
    same(read("started"),dict(pin=pin),"supervision")
    term = read("terminal.json")
    count,reason = term["verified"],term["reason"]
    schedule = p["jobs"]
    n = len(schedule)
    check(type(count) is int and 0<=count<=n and
          ((not reason and count==n and reason=="") or reason in FAIL),"terminal")
    previous,last,results = pin,0,[]
    for j in range(count+int(bool(reason) and count<n)):
        name = f"{j:02}"
        link = F["marker"](pin,j,previous)
        same(read(name+".started"),link,"attempt order")
        if j==count:
            previous = files[name+".started"]
            break
        rec = read(name+".json")
        results.append(verify(p,tools,prior,schedule[j],rec,link,ctx,last,results))
        previous,last = files[name+".json"],rec["ended_ns"]
    extra = {}
    if reason:
        guard = term["failed_guard"]
        failure(guard,schedule[min(count,n-1)]["service"],reason)
        extra["failed_guard"] = guard
    same(term,dict(pin=pin,verified=count,previous=previous,reason=reason,
                   cleaned=reason!="cleanup",**extra),"terminal")
    check(set(files)=={f.name for f in folder.iterdir()},"storage")
    return p,files,dict(schema=1,profile=PROFILE,size=N,mode=p["mode"],pin=pin,terminal=term,
        evidence=digest(encode(files)),reference_pin=p["reference_pin"],reference_stamp=p["reference_stamp"],
        complete=not reason,jobs=results,forced_ids=sum(r["forced_ids"] for r in results),
        fresh_agent_quality=prior["report"]["fresh_agent_quality"],
        agent_quality_failures=prior["report"]["agent_quality_failures"],
        **decision(p["mode"],results,not reason))


def replay(folder,pin,evidence,tokenizer):
    ctx = F["context"](tokenizer)
    report = inspect(Path(folder),pin,parents(ctx),ctx)[2]
    check(report["evidence"]==evidence,"wrong seal")
    return report


def capture(args,p,step,link,base,scratch,key):
    i,arm = step["service"],step["arm"]
    sweeps = []
    def observe(pid,start_s):
        origin = round(start_s*1e9)
        first = time.monotonic_ns()-origin
        sample = driver["observe"](pid,start_s)
        last = time.monotonic_ns()-origin
        sweeps.append([first,last])
        return sample
    def environment(model,root,index,pin):
        env = A["environment"](model,root,index,pin)
        for _,flag,_,_ in MODES.values():
            check(flag not in env,"preflight")
        if arm in ("marks","tail64","full"):
            env[MODES[p["mode"]][1]] = "1" if arm=="marks" else arm
        return env
    parent = dict(A,driver=dict(driver,observe=observe),environment=environment,
                  capture=bind(A["capture"],environment=environment))
    rec = bind(Q["capture"],A=parent)(args,p,i,link,base,scratch,key)
    return dict(rec,sweep_ns=sweeps)


def live(stage,base,binary,xcode):
    if "dependencies" in stage and callable(stage["dependencies"]):
        stage["dependencies"](xcode)
    return bind(A["live"],S=stage)(base,binary)


def supervise(args,prior,ctx):
    folder,pin = args.folder,args.pin
    denied = {"OS_PROJECT_RESTORE_FIT","OS_RESEARCH_ARCHIVE","OS_PROBE_TIMING_ONLY",
              "OS_PROJECT_RESTORE_SERVICE","OS_PROJECT_SERVICE_PLAN",V["FD"]}
    denied.update(values[1] for values in MODES.values())
    check(all(os.environ.get(k)=="1" for k in F["GUARDS"]) and not denied.intersection(os.environ),"preflight")
    p,tools = registered(folder,pin,prior)
    preflight = bind(A["preflight"],live=lambda b,x:live(tools["stage"],b,x,args.xcode))
    check(not folder.stat().st_mode&0o077 and {f.name for f in folder.iterdir()}=={"plan.json"},
          "new private registration required")
    put(folder/"started",dict(pin=pin))
    previous,last,results,reason,phase = pin,0,[],"","storage"
    temp,key = None,bytearray()
    try:
        for step in p["jobs"]:
            j,i = step["index"],step["service"]
            args.guard = dict(sampled_peak_bytes=0,gpu_busy_pct=[])
            link = F["marker"](pin,j,previous)
            put(folder/f"{j:02}.started",link)
            previous = digest(encode(link))
            phase = "preflight"
            if not j:
                same(driver["platform"](),p["platform"],"preflight")
                base = driver["system_swaps"]()
                temp = tempfile.TemporaryDirectory(prefix="restore-window-")
                scratch = Path(temp.name).resolve()/"synthetic"
                key = bytearray(os.urandom(32))
            F["resources"](base)
            phase = "checkpoint"
            preflight(args,p,ctx)
            if j:
                check(F["archive_stamp"](scratch,N)==saved,"archive")
            phase = "child"
            rec = capture(args,p,step,link,base,scratch,key)
            phase = "archive"
            if not j:
                saved = F["archive_stamp"](scratch,N)
            else:
                check(F["archive_stamp"](scratch,N)==saved,"archive")
            phase = "verification"
            result = verify(p,tools,prior,step,rec,link,ctx,last,results)
            phase = "storage"
            put(folder/f"{j:02}.json",rec)
            previous,last = digest(encode(rec)),rec["ended_ns"]
            results.append(result)
        phase = "postflight"
        preflight(args,p,ctx)
        F["resources"](base)
    except BaseException as exc:
        message = str(exc).split(" ",1)[0]
        reason = "interrupt" if isinstance(exc,(KeyboardInterrupt,SystemExit)) else (
            message if message in FAIL else phase)
    finally:
        key[:] = bytes(len(key))
        if temp:
            try:
                temp.cleanup()
                check(not Path(temp.name).exists(),"cleanup")
            except BaseException:
                reason = "cleanup"
    extra = dict(failed_guard=args.guard) if reason else {}
    put(folder/"terminal.json",dict(pin=pin,verified=len(results),previous=previous,reason=reason,
                                    cleaned=reason!="cleanup",**extra))
    return inspect(folder,pin,prior,ctx)[2]


seal = bind(A["seal"],inspect=inspect)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode",required=True)
    for name in ("init","run","seal","replay"):
        a = sub.add_parser(name)
        a.add_argument("folder",type=Path)
        a.add_argument("--tokenizer",type=Path,required=True)
        if name in ("init","run"):
            for opt in ("--base","--binary","--xcode"):
                a.add_argument(opt,type=Path,required=True)
        if name!="init":
            a.add_argument("--pin",required=True)
        if name=="init":
            a.add_argument("--study",choices=MODES,required=True)
        if name=="run":
            a.add_argument("--fixtures",type=Path,required=True)
        if name=="seal":
            a.add_argument("--out",type=Path,required=True)
        if name=="replay":
            a.add_argument("--evidence",required=True)
    args = cli.parse_args()
    ctx = F["context"](args.tokenizer)
    prior = parents(ctx)
    if args.mode=="init":
        parts = components(args.study)
        build = live(parts[1]["stage"],args.base,args.binary,args.xcode)
        p = plan(args.study,build,prior,parts)
        args.folder.mkdir(parents=True,mode=0o700,exist_ok=False)
        put(args.folder/"plan.json",p)
        print(digest(encode(p)))
        return
    if args.mode=="run":
        args.model = Path(os.environ["OSCILLA_MODEL_DIR"])
        def abort(*_):
            raise KeyboardInterrupt
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,abort)
        report = supervise(args,prior,ctx)
    elif args.mode=="seal":
        args.short = None
        report = seal(args,prior,ctx)
    else:
        report = inspect(args.folder,args.pin,prior,ctx)[2]
        check(report["evidence"]==args.evidence,"wrong seal")
    print(encode(report).decode(),end="")
    if args.mode=="run" and not report["complete"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Probe rejected. Check prerequisites, registration and terminal receipt.") from None
