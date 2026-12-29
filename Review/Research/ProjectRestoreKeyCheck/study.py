"""Five isolated 32K K32/V64 fresh controls. No archive key enters any child."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
import signal

HERE = Path(__file__).resolve().parent
CAP = HERE.parent/"ProjectRestoreCapCheck/study.py"
BASE = "416394dd87d8f354a4ef5400070afdf88da7bd3aec0bb6ffd43a52638a1686d7"
STAGE = "f4d1972e64201ba200ae97f6b6c197b910d946c263cd2cc48adc0b3d8f5b3edf"
QUALITY = "f5cf9aaf4795991ca0092bfed698058a8b10b5db0854bdc50481d973dda1381e"
G64 = "35be0132fc24f603a25101901b34755811039f45b706bbd65bbde21ab98074da"
K32 = "7073e6800a72bce689c3fe8ada085e623abd040cd0b56ef839a5b426a1d89386"
if CAP.is_symlink() or sha256(CAP.read_bytes()).hexdigest()!=BASE:
    raise ValueError("changed collector")
Q = runpy.run_path(str(CAP))
S = Q["load"](HERE.parent/"ProjectRestoreKeys/stage.py",STAGE)
M = Q["load"](HERE.parent/"ProjectRestoreKeyQuality/quality.py",QUALITY)
A,C,V,F,bind,check,same,digest,encode,parse,bounded = (
    Q[k] for k in ("A","C","V","F","bind","check","same","digest","encode","parse","bounded"))
put = F["put"]
N = 32704
JOBS = C["JOBS"][:5]
FLAG = "OS_PROJECT_RESTORE_KEYS"
FAIL = Q["FAIL"] | {"scoring","control","lifetime"}


def plan(build,ctx,refs):
    S["validate_build"](build)
    check(refs["parents"]["rc-32704-01"]["index"]==G64 and
          refs["parents"]["sharedk32-32704-01"]["index"]==K32,"reference")
    check(tuple(S["JOBS"])==JOBS and S["FLAG"]==FLAG and S["ROW"]==48640
          and S["RESERVE"]==2560*48640,"source")
    return dict(schema=1,size=N,profile=S["PROFILE"],jobs=JOBS,assets=A["reg"]["registration"](build["binary"]),
                stages=S["receipt"](),build=build,collector=digest(bounded(HERE/"study.py")),
                baseline=BASE,quality=QUALITY,stage=STAGE,parents=refs["parents"],
                platform=A["api"]["HOST"],manifest=F["verify"]["MANIFEST_PIN"],fixtures=C["compound"](N,ctx),
                bytes_per_row=S["ROW"],reserve_bytes=S["RESERVE"],ceiling_bytes=2560<<20,
                min_free_bytes=F["FREE"],sample_limit=F["LIMIT"],max_gpu_pct=15,max_gap_s=1.5,
                timeout_s=F["TTL"],enabled_by=FLAG,loaded=False,fit=False,history_reuse=0,
                forced_limits=[64,64,64,64,256],quality_scored=[True,True,True,True,False],
                authorization="fresh_synthetic_controls_only")


def registered(folder,pin,refs,ctx,short):
    check(short is None and not folder.is_symlink() and C["sha"](pin),"source")
    raw = bounded(folder/"plan.json",pin)
    p = parse(raw)
    check(raw==encode(plan(p["build"],ctx,refs)),"registration")
    return p,refs


def response(n,i,pin,row,fixtures,ctx,refs,fresh):
    check(n==N and 0<=i<5,"fixture")
    result = M["response"](i,pin,row,fixtures,ctx,refs)
    h = row["turns"][0]["usage"]["cache_sha256"]
    check(h not in fresh.values() and i not in fresh,"duplicate")
    fresh[i] = h
    return result


base_check = bind(A["verify_record"],C=dict(C,response=response))


def verify_record(p,i,rec,start,ctx,refs,fresh,previous):
    data = dict(rec)
    phase = data.pop("phases")
    outcome = base_check(p,i,data,start,ctx,refs,fresh,previous)
    clocks = V["complete"](N,i,rec,A["api"]["estimate"])
    check(not clocks["limit_changed"] and len(phase["marks"])==6,"phase")
    row = rec["row"]
    check(len(row["turns"])==1,"clock")
    t = row["turns"][0]
    points = phase["marks"]
    # Check the entire lifecycle, with the original clock and unchanged cache limit.
    sequence = [row["entry_offset_ns"], *[m["offset_ns"] for m in points[:3]],
                *[row["entry_offset_ns"]+t[k+"_ns"] for k in ("start","first","last","end")],
                points[3]["offset_ns"], row["entry_offset_ns"]+row["done_ns"],
                *[m["offset_ns"] for m in points[4:]],rec["elapsed_ns"]]
    check(all(a<b for a,b in zip(sequence,sequence[1:])),"clock")
    allocation = (2560 if i==4 else 32768)*48640
    check(points[0]["active"]==points[1]["active"]==points[2]["active"]
          and points[3]["active"]-points[2]["active"]==allocation and
          points[4]["active"]==points[5]["active"]==8,"lifetime")
    return dict(outcome,phase_summary=clocks,match_sha256=Q["fingerprints"](row),
                allocated_bytes=allocation,original_k32_anchor=i<2)


def inspect(folder,pin,refs,ctx,short=None):
    p,refs = registered(folder,pin,refs,ctx,short)
    files = {"plan.json":pin}
    def take(name):
        raw = bounded(folder/name)
        files[name] = digest(raw)
        obj = parse(raw)
        check(raw==encode(obj),"noncanonical")
        return obj
    same(take("started"),dict(pin=pin),"supervision")
    term = take("terminal.json")
    count,reason = term["verified"],term["reason"]
    check(type(count) is int and 0<=count<=5 and
          ((reason=="" and count==5) or reason in FAIL),"terminal")
    extra = {}
    if reason:
        guard = term["failed_guard"]
        peak,loads = guard["sampled_peak_bytes"],guard["gpu_busy_pct"]
        check(type(peak) is int and 0<=peak<=1<<40 and type(loads) is list and len(loads)<=3
              and all(x is None or type(x) is int and 0<=x<=100 for x in loads) and
              {"sampled_peak_bytes","gpu_busy_pct"}<=set(guard)<=
              {"sampled_peak_bytes","gpu_busy_pct","phases"},"guard")
        if "phases" in guard:
            V["validate"](N,min(count,4),guard["phases"],False,peak)
        else:
            check(peak==0,"guard")
        if reason=="peak":
            check(peak>=F["LIMIT"] or any(max(m["peak"],m["rss_high"])>=F["LIMIT"]
                  for m in guard.get("phases",{}).get("marks",[])),"guard")
        extra["failed_guard"] = guard
    previous,last,results,rows,fresh = pin,0,[],[],{}
    for i in range(count+int(bool(reason) and count<5)):
        name = f"{i:02}"
        start = F["marker"](pin,i,previous)
        same(take(name+".started"),start,"attempt order")
        if i==count:
            previous = files[name+".started"]
            break
        rec = take(name+".json")
        results.append(verify_record(p,i,rec,start,ctx,refs,fresh,last))
        rows.append(rec["row"])
        previous,last = files[name+".json"],rec["ended_ns"]
    same(term,dict(pin=pin,verified=count,previous=previous,reason=reason,
                   cleaned=reason!="cleanup",**extra),"terminal")
    check(set(files)=={f.name for f in folder.iterdir()},"unexpected record")
    quality = M["review"](rows,pin,p["fixtures"],ctx,refs)
    return p,files,dict(schema=1,profile=p["profile"],size=N,pin=pin,evidence=digest(encode(files)),
        complete=not reason,terminal=term,jobs=results,quality=quality,history_reuse=0,
        forced_ids=sum(x["forced_ids"] for x in results),
        quality_prerequisite=not reason and quality["eligible"] is True,
        fresh_only=True,chat_quality_assessed=False,restoration_tested=False,release_qualified=False,
        timing_eligible=False,live_admission=False)


def environment(model,scratch,i,pin):
    check(type(i) is int and 0<=i<5,"fixture")
    env = A["environment"](model,scratch,i,pin)
    check("OS_RESEARCH_ARCHIVE" not in env and "OS_PROJECT_RESTORE_FIT" not in env,"preflight")
    env[FLAG] = "1"
    return env


def capture(args,p,i,link,base,scratch,key):
    # The inherited supervisor owns a disposable workspace. No key bytes or
    # archive names pass to these five fresh-only children.
    check(0<=i<5,"source")
    launcher = dict(A,environment=environment,capture=bind(A["capture"],environment=environment))
    return bind(Q["capture"],A=launcher)(args,p,i,link,base,scratch,b"")


live = bind(A["live"],S=S)
preflight = bind(A["preflight"],live=live)
supervise = bind(A["supervise"],JOBS=JOBS,registered=registered,capture=capture,inspect=inspect,
                 verify_record=verify_record,preflight=preflight,FAIL=FAIL)
seal = bind(A["seal"],inspect=inspect)


def replay(folder,pin,evidence,tokenizer):
    ctx = F["context"](tokenizer)
    report = inspect(Path(folder),pin,M["controls"](ctx),ctx)[2]
    check(report["evidence"]==evidence,"wrong seal")
    return report


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode",required=True)
    for name in ("init","run","seal","replay"):
        a = sub.add_parser(name)
        a.add_argument("folder",type=Path)
        a.add_argument("--tokenizer",type=Path,required=True)
        if name in ("init","run"):
            a.add_argument("--base",type=Path,required=True)
            a.add_argument("--binary",type=Path,required=True)
        if name!="init":
            a.add_argument("--pin",required=True)
        if name=="run":
            a.add_argument("--fixtures",type=Path,required=True)
        if name=="seal":
            a.add_argument("--out",type=Path,required=True)
        if name=="replay":
            a.add_argument("--evidence",required=True)
    args = cli.parse_args()
    args.short = None
    ctx = F["context"](args.tokenizer)
    refs = M["controls"](ctx)
    if args.mode=="init":
        p = plan(live(args.base,args.binary),ctx,refs)
        args.folder.mkdir(parents=True,mode=0o700,exist_ok=False)
        put(args.folder/"plan.json",p)
        print(digest(encode(p)))
        return
    if args.mode=="run":
        check(not {FLAG,V["FD"],"MLX_METAL_GPU_ARCH","OS_PROJECT_RESTORE_CHUNK_MARKS","OS_RESTORE_TILE"}.intersection(os.environ),
              "preflight")
        args.model = Path(os.environ["OSCILLA_MODEL_DIR"])
        def abort(*_):
            raise KeyboardInterrupt
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,abort)
        report = supervise(args,refs,ctx)
    elif args.mode=="seal":
        report = seal(args,refs,ctx)
    else:
        report = inspect(args.folder,args.pin,refs,ctx)[2]
        check(report["evidence"]==args.evidence,"wrong seal")
    print(encode(report).decode(),end="")
    if args.mode=="run" and not report["complete"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Key control rejected. Check prerequisites, registration and terminal receipt.") from None
