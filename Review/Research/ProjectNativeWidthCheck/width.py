"""Replay two separately built native cache widths. Only run launches a probe."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
from statistics import mean, median
from tempfile import TemporaryDirectory


HERE=Path(__file__).resolve().parent
FAST="0a5942c3c928fbad2e3085bc9cfca87bd26ef87cfb5e7ac2d8728fa53b2c156d"
helper=HERE.parent/"ProjectFastK32Check/fast.py"
if helper.resolve()!=helper or sha256(helper.read_bytes()).hexdigest()!=FAST:
    raise ValueError("changed registered device and replay helper")
f=runpy.run_path(str(helper))
c,s,g,kv,lib,N,device,write=(f[k] for k in ("c","s","g","kv","lib","N","device","write"))
check,digest,encode,bounded,valid=(c[k] for k in ("check","digest","encode","bounded","valid"))
EVIDENCE="ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b"
FAST_STAGE="ef211da71b490b0f26e3e89410e8a28bcd00e2baa56d670b05d479ceaf718976"
STAGES={"g64":"553e79b2b975579cdbbec596a5957292910d0733ffbff9a7fca17c4d6c954024",
        "k32":"9c55e2dd7129c628973b0236fa9281e5bcbb969107b5ca23b4cd989fdcd688c5"}
DECODERS={"g64":"adac14af6fc9ad76fe87005afa825884caf771bba13b32af22627fe1b33eb5ab",
          "k32":"f8fbba16771d4804fc3d22fd9c6b7f5b1ec1cd562551ce981c85ac2135919e31"}
GROUP={"g64":64,"k32":"k32"}
WIDTH={"g64":64,"k32":{"key":32,"value":64}}
ROW={"g64":46080,"k32":48640}
ARMS=("g64","k32")
CASES=tuple(name for _,name in s["ORDER"][1:])
ORDER=[(name,arm) for i,name in enumerate(CASES) for arm in (ARMS[::-1] if i%4 in (0,3) else ARMS)]
CLOCKS=("ttft_s","forced_completion_s")
MEMORY=("allocation_bytes","sampled_peak_bytes","footprint_peak_bytes","resident_bytes")
PREFIX=b"M5_WIDTHS "


def inputs(tok):
    # The original wording generator also restores the second dictionary vocabulary.
    q=lib["quality"]
    manifest,stations,raw=q["registered"](tok)
    check(digest(raw)==lib["STUDY"],"earlier station workload")
    work=lib["work"]
    project,files=work["generate"](tok)
    check(digest(work["manifest_bytes"](project))==lib["PROJECT"],"earlier project workload")
    data={}
    for j in project["cases"]:
        key=(j["size"],j["name"])
        if key in s["ORDER"]:
            data[key]=(files[j["path"]],j,None,None)
    for j in manifest["jobs"]:
        if j["arm"]=="original":
            name=j["split"]+"_"+j["document"]
            data[N,name]=(stations[f'{j["index"]:02}.ids.json'],j,None,None)
    check(set(data)==set(s["ORDER"]),"wrong screen cases")
    for (n,_),(raw,case,_,_) in data.items():
        check(digest(raw)==lib["stimulus"](case) and lib["valid_ids"](lib["parse"](raw),n),
              "original stimulus identity")
    return data


class Prior(s["Screen"]):
    """Restore both K32-02 streams and the associated prior G64 controls."""
    def __init__(self,tokenizer,screen):
        folder,pin,evidence=screen
        root=Path(folder)
        check((pin,evidence)==(c["PIN"],EVIDENCE) and root.is_dir() and not root.is_symlink(),
              "full K32-02 registration required")
        self.tok,self.lib,self.profile=lib["work"]["tokenizer"](tokenizer),lib,"k32"
        self.data=inputs(self.tok)
        parent=lib["parse"](bounded(s["EVIDENCE"]/"plan.json",s["PARENT"]))
        raw=bounded(root/"plan.json",pin)
        binaries=lib["parse"](raw)["registered_cli"]
        plan=c["audit"]["prior_plan"](parent,"k32",binaries["k32"])
        check(encode(plan)==raw and plan["checkpoint"]==kv["CHECKPOINT"],"parent plan drift")
        self.blocked={lib["CLI"],*binaries.values(),*parent["registered_cli"].values()}
        self.objects=dict(zip(g["OBJECTS"],plan["objects"],strict=True))
        observed,receipt,_=self.history(root,pin,plan,18)
        check(receipt==evidence,"different K32-02 evidence")
        last=lib["parse"](bounded(root/"17.trace.json"))
        self.after=last["spawn_ns"]+round(last["wall_s"]*1e9)
        self.anchors={}
        self.jobs=[]
        for old in plan["jobs"]:
            n,name,group=old["n"],old["name"],old["group"]
            row,proc=observed[n,name,group]
            raw,case,_,_=self.data[n,name]
            ids=row["token_ids"]
            score=c["score"](self.tok,name,case,ids)
            check(proc["sampled_peak_bytes"]<c["LIMIT"] and not score["foreign_marker"] and
                  digest(raw)==old["prompt_file_sha256"],"earlier safety or input drift")
            if group==64:
                check(score["ids_sha256"]==old["control"]["ids_sha256"],"earlier G64 drift")
            if n==N:
                profile="g64" if group==64 else "k32"
                self.anchors[name,profile]=(ids,dict(index=old["index"],score=score))
        for i,(name,profile) in enumerate(ORDER):
            prior=self.anchors[name,profile][1]
            source=plan["jobs"][(i^1)+2]
            check(source["index"]==prior["index"] and source["name"]==name and
                  source["group"]==GROUP[profile],"order must reverse K32-02 within every pair")
            self.jobs.append(dict(index=i,n=N,name=name,arm=profile,group=GROUP[profile],prior=prior,
                allocated=33792*ROW[profile],prompt_file_sha256=source["prompt_file_sha256"],
                command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                env={"OS_NATIVE_WIDTH":profile}))
        self.binding=dict(plan=pin,evidence=evidence,executables=binaries,rows_bound=18,rows_replayed=18)


def build(path,profile,prior):
    check(path.name=="oscilla" and path.is_file() and not path.is_symlink() and os.access(path,os.X_OK),
          "registered executable required")
    root=path.parent
    h=STAGES[profile]
    stage=lib["parse"](bounded(root/"stage.json",h))
    prompts={f'{N}/{j["name"]}':j["prompt_file_sha256"] for j in prior.jobs}
    lib["fields"](stage,"native width stage",schema=1,profile="native-"+profile,kv_bits=4,
                  parent_stage=s["STAGES"][GROUP[profile]],fast_parent=FAST_STAGE,seen_plan=c["PIN"],
                  m5_parent=c["M5"],audit_format="disabled",forced_predictions=64,prompts=prompts,
                  kv_group_size=WIDTH[profile],row_bytes=ROW[profile])
    check(digest(encode(stage["m5_sources"]))=="e59b788ea49eb50eb7397d88dffc9cc523baddc9f4fd3d2a6f5755a9ea564d72",
          "different native reader")
    sources={k:v for k,v in stage["output"].items() if k.startswith("Sources/")}
    check(digest(encode(sources))==DECODERS[profile],"different native decoder")
    check({"build.sh","Sources/OscillaEngine/Engine.cpp",
           "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift",
           "Apps/BaselineBench/Sources/oscilla/Command.swift"}<=stage["output"].keys(),"missing staged sources")
    for name,pin in stage["output"].items():
        check(not Path(name).is_absolute() and ".." not in Path(name).parts and
              (root/name).resolve()==root.resolve()/name and valid(pin),"unsafe source path")
        bounded(root/name,pin)
    check(bounded(root/"build-inputs.json")==encode(dict(stage=h,objects=prior.objects)),
          "different Release objects")
    hashed=sha256()
    with path.open("rb") as binary:
        for chunk in iter(lambda:binary.read(1<<20),b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def route(j):
    arm=j["arm"]
    return dict(schema=1,arm="native",profile=arm,audit=False,active_kv=None,n=N,reused=0,limit=64,
                width=2044,chunks=16,pitch=33792,kg=64 if arm=="g64" else 32,vg=64,
                active=N+63,appends=40*17,projections=39*5*16,tails=39*5,
                histories=39*15,history_tails=39,fused=39*16,prompt_sha256=j["prompt_file_sha256"])


def stderr(raw,j):
    expected=route(j)
    check(raw==PREFIX+encode(expected),"wrong native widths, counters or diagnostics")
    return expected


def compare(rows):
    x,y=rows
    check(x["case"]==y["case"] and {x["arm"],y["arm"]}==set(ARMS),"bad native pairing")
    left,right=(x,y) if x["arm"]=="g64" else (y,x)
    result=dict(case=x["case"],first=x["arm"],g64_index=left["index"],k32_index=right["index"],
                gap_s=(y["spawn_ns"]-x["end_ns"])/1e9,
                matching_anchors=x["matched_anchor"] and y["matched_anchor"])
    for key in CLOCKS+MEMORY:
        a,b=left[key],right[key]
        result[key]=dict(g64=a,k32=b,delta=b-a,delta_pct=100*(b/a-1))
    return result


def timing(pairs,key):
    def stats(items):
        x=[p[key] for p in items]
        a,b=(mean(t[k] for t in x) for k in ARMS)
        return dict(pairs=len(items),g64_mean=a,k32_mean=b,delta_pct=100*(b/a-1),
                    g64_median=median(t["g64"] for t in x),k32_median=median(t["k32"] for t in x),
                    median_delta=median(t["delta"] for t in x),wins=sum(t["delta"]<0 for t in x),
                    no_mean_loss=b<=a)
    total=stats(pairs)
    order={k:stats([p for p in pairs if p["first"]==k]) for k in ARMS if any(p["first"]==k for p in pairs)}
    leave={p["case"]:stats(pairs[:i]+pairs[i+1:]) for i,p in enumerate(pairs)} if len(pairs)>1 else {}
    held=total["no_mean_loss"] and all(x["no_mean_loss"] for x in (*order.values(),*leave.values()))
    return dict(total,by_first=order,omit=leave,all_checks_hold=len(pairs)==8 and held)


def summarize(rows,pairs,complete):
    clocks={key:timing(pairs,key) for key in CLOCKS} if pairs else {}
    profiles={}
    for k in ARMS:
        part=[r for r in rows if r["arm"]==k]
        profiles[k]=dict(processes=len(part),matching_ids=sum(x["matching_ids"] for x in part),
             correct=sum(x["correct"] for x in part),fields=sum(len(x["fields"]) for x in part),
             strict=sum(x["strict"] for x in part),stops=sum(x["stop_id"] is not None for x in part),
             samples=sum(x["samples"] for x in part),exit_misses=sum(x["confirmed_exit_misses"] for x in part),
             **{key:max((x[key] for x in part),default=None) for key in MEMORY})
    return dict(clocks=clocks,profiles=profiles,matched_ids=sum(r["matching_ids"] for r in rows),
                compared_ids=64*len(rows),matched_through_stop=sum(r["matched_through_stop"] for r in rows),
                no_mean_loss=complete and all(clocks[k]["all_checks_hold"] for k in CLOCKS))


class Study(s["Screen"]):
    # The common seal only exports the exact receipts returned by collect() and replays the copy.
    seal=f["Study"].seal

    def __init__(self,tokenizer,screen):
        prior=Prior(tokenizer,screen)
        self.old,self.data,self.tok,self.lib,self.profile=prior,prior.data,prior.tok,lib,"k32"
        self.jobs=prior.jobs

    def plan(self,pins):
        check(set(pins)==set(ARMS) and all(valid(h) and h not in self.old.blocked for h in pins.values())
              and len(set(pins.values()))==2,"two new distinct binaries required")
        return dict(schema=1,runner=digest(Path(__file__).read_bytes()),helper=FAST,screen=self.old.binding,
                    stage=STAGES,decoders=DECODERS,fast_parent=FAST_STAGE,m5_parent=c["M5"],registered_cli=pins,
                    objects=self.old.objects,build_inputs={k:digest(encode(dict(stage=h,objects=self.old.objects)))
                                                          for k,h in STAGES.items()},
                    checkpoint=kv["CHECKPOINT"],inputs=lib["assets"]["inputs_sha256"],
                    host=lib["classic"]["HOST"],power="AC Power",max_gap_s=g["MAX_GAP"],jobs=self.jobs,
                    rules="Reverse all eight 32K pairs. Match each profile's 64 prior IDs and score. "
                    "Stop on drift or invalid route, failed process, preflight, sampling, power, swap "
                    "or peak >=12 GiB. Hold if K32 mean first-ID or forced time increases overall, "
                    "in either order, or with any one request omitted. No cache or release decision.")

    def registered(self,root,pin):
        check(valid(pin) and root.is_dir() and not root.is_symlink(),"invalid study")
        raw=bounded(root/"plan.json",pin)
        expected=self.plan(lib["parse"](raw)["registered_cli"])
        check(encode(expected)==raw,"registration drift")
        return expected

    def observation(self,kept,trace,j,binary,prev,end):
        t=dict(trace)
        info=t.pop("route")
        check(encode(t.pop("exit_code"))==b"0\n","nonzero exit")
        side=PREFIX+encode(info)
        stderr(side,j)
        check(t.pop("stderr_sha256")==digest(side),"diagnostic digest")
        row,proc,stop=self.validate(kept,t,j,binary,prev,end)
        name,arm=j["name"],j["arm"]
        ids=row["token_ids"]
        score=c["score"](self.tok,name,self.data[N,name][1],ids)
        anchor,old=self.old.anchors[name,arm]
        changed=[i for i,(x,y) in enumerate(zip(ids,anchor,strict=True)) if x!=y]
        failures=[]
        if changed:
            failures.append("anchor_predictions")
        if score!=old["score"]:
            failures.append("anchor_score_or_sequence")
        if score["foreign_marker"]:
            failures.append("foreign_ticket")
        if proc["sampled_peak_bytes"]>=c["LIMIT"]:
            failures.append("sampled_at_or_above_12_gib")
        return dict(score,index=j["index"],arm=arm,case=name,prior_index=old["index"],
                    matched_anchor=not changed,matching_ids=64-len(changed),failures=failures,
                    first_changed_index=changed[0] if changed else None,
                    matched_through_stop=score["through_stop_sha256"]==old["score"]["through_stop_sha256"],
                    spawn_ns=t["spawn_ns"],end_ns=stop,elapsed_s=proc["elapsed_s"],
                    ttft_s=row["ttft_s"],first_text_s=row["first_text_s"],decode_tps=row["decode_tps"],
                    forced_completion_s=s["whole"](row),allocation_bytes=row["kv_allocated_bytes"],
                    samples=proc["samples"],confirmed_exit_misses=proc["possible_exit_polls"],
                    sampled_peak_bytes=proc["sampled_peak_bytes"],sampled_peak_gib=proc["sampled_peak_bytes"]/g["GIB"],
                    footprint_peak_bytes=row["phys_footprint_peak_bytes"],resident_bytes=row["resident_bytes"])

    def collect(self,root,pin):
        plan=self.registered(root,pin)
        files={"plan.json":pin}
        names={path.name for path in root.iterdir()}
        def read(name):
            data=bounded(root/name)
            files[name]=digest(data)
            return data
        rows,pairs,failures=[],[],[]
        prev,end=pin,self.old.after
        cursor=0
        for j in self.jobs:
            i=j["index"]
            attempt,result,trace=[f"{i:02}.{k}.json" for k in ("attempt","result","trace")]
            if attempt not in names:
                break
            check(not failures,"attempt after a failure")
            check(read(attempt)==encode(dict(index=i,plan=pin,previous=prev)),"attempt chain drift")
            cursor+=1
            if trace not in names:
                if result in names:
                    orphan=lib["parse"](read(result))
                    check(orphan["text"] is None and orphan["prompt_ids"] is None,"unredacted orphan")
                    self.response(dict(orphan,text=self.tok.decode(orphan["token_ids"]),
                                  prompt_ids=lib["parse"](self.data[N,j["name"]][0])),j)
                failures.append(dict(index=i,reasons=["started_without_receipt"]))
                break
            raw=read(trace)
            t=lib["parse"](raw)
            if "failed_phase" in t:
                phase,code=t["failed_phase"],t["exit_code"]
                check(phase in device["PHASES"] and (code is None or type(code) is int) and
                      raw==encode(dict(index=i,previous=prev,failed_phase=phase,exit_code=code)),
                      "unregistered failure receipt")
                failures.append(dict(index=i,reasons=[phase],exit_code=code))
                break
            binary=plan["registered_cli"][j["arm"]]
            item=self.observation(read(result),t,j,binary,prev,end)
            rows.append(item)
            if i%2:
                pairs.append(compare(rows[-2:]))
            if item["failures"]:
                failures.append(dict(index=i,reasons=item["failures"]))
            end,prev=item["end_ns"],digest(raw)
        check(names==set(files),"incomplete or extraneous evidence")
        return rows,pairs,failures,files,prev,cursor,end

    def replay(self,root,pin,partial=False,evidence=None):
        rows,pairs,failures,files,_,cursor,_=self.collect(root,pin)
        check(cursor>0 and (partial or cursor==len(ORDER)),"incomplete run, use --partial")
        receipt=digest(encode(files))
        check(evidence is None or evidence==receipt,"evidence drift")
        complete=not partial and len(rows)==len(ORDER) and not failures
        return dict(summarize(rows,pairs,complete),plan_sha256=pin,evidence_sha256=receipt,prior=self.old.binding,
                    attempts=cursor,processes=len(rows),complete=complete,partial=partial,failures=failures,
                    rows=rows,pairs=pairs,release_qualified=False,
                    scope="Native G64 and K32/V64 on eight seen 32K inputs, one process each. "
                    "Times end at ID 1 or forced ID 64. No natural-stop timing, state equality or release claim.")


def builds(study,paths):
    return {k:build(paths[k],k,study.old) for k in ARMS}


def run(study,root,pin,index,paths,model):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 queue required")
    check(lib["driver"]["platform"]()==lib["classic"]["HOST"] and shutil.disk_usage(root).free>10*g["GIB"],
          "wrong host or low storage")
    plan=study.registered(root,pin)
    _,_,failures,_,prev,cursor,end=study.collect(root,pin)
    check(not failures and cursor==index and 0<=index<len(ORDER),"started, failed or out-of-order trial")
    def attest():
        check(builds(study,paths)==plan["registered_cli"],"changed binary or stage")
    attest()
    j=plan["jobs"][index]
    arm=j["arm"]
    binary=plan["registered_cli"][arm]
    stem=f"{index:02}"
    write(root/(stem+".attempt.json"),encode(dict(index=index,plan=pin,previous=prev)))
    state=dict(phase="prepare",code=None)
    try:
        with TemporaryDirectory(prefix="native-width-") as tmp:
            kept,trace=device["capture"](dict(c,stderr=stderr),study,model,paths[arm],j,binary,prev,Path(tmp),state)
        state["phase"]="stage"
        attest()
        state["phase"]="verify"
        study.observation(kept,trace,j,binary,prev,end)
    except BaseException as exc:
        phase="interrupted" if isinstance(exc,(InterruptedError,KeyboardInterrupt)) else state["phase"]
        write(root/(stem+".trace.json"),encode(dict(index=index,previous=prev,failed_phase=phase,
                                                    exit_code=state["code"])))
        raise SystemExit(f"attempt {index} stopped at {phase}, use partial replay") from None
    write(root/(stem+".result.json"),kept)
    write(root/(stem+".trace.json"),encode(trace))
    result=study.replay(root,pin,partial=True)
    print(json.dumps(result["rows"][-1],allow_nan=False))
    if result["failures"]:
        raise SystemExit("adverse result, no further attempts permitted")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("init","run","replay","seal"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--screen",nargs=3,metavar=("DIR","PIN","EVIDENCE"),required=True)
    parser.add_argument("--tokenizer",type=Path)
    parser.add_argument("--g64",type=Path)
    parser.add_argument("--k32",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--index",type=int,choices=range(16))
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--evidence")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    if args.mode!="init" and not valid(args.pin):
        parser.error("external plan --pin required")
    if args.mode in ("init","run"):
        if not args.g64 or not args.k32 or args.partial or args.evidence:
            parser.error("init/run require --g64, --k32 and no replay flags")
        paths={k:getattr(args,k).absolute() for k in ARMS}
    if args.mode=="seal" and not args.out:
        parser.error("seal requires a fresh --out")
    if args.mode=="run":
        if args.index is None:
            parser.error("one --index per invocation")
        model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
        tokenizer=model/"tokenizer.json"
    else:
        if not args.tokenizer:
            parser.error("init/replay/seal require --tokenizer")
        tokenizer=args.tokenizer
    study=Study(tokenizer,args.screen)
    if args.mode=="init":
        raw=encode(study.plan(builds(study,paths)))
        args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(args.root/"plan.json",raw)
        print(digest(raw))
    elif args.mode=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        run(study,args.root,args.pin,args.index,paths,model)
    else:
        args_common=args.partial,args.evidence
        if args.mode=="seal":
            result=study.seal(args.root,args.pin,args.out,*args_common)
        else:
            result=study.replay(args.root,args.pin,*args_common)
        print(json.dumps(result,indent=2,allow_nan=False))
        if result["failures"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
