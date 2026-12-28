"""Single-binary K32/V64 prefill study. Only run launches a process."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
CONTRACT="10a9385d363211bfd276c590c5a495c2f49617a3c91dfdf4fb6e292f14ed9c3c"
LAUNCH="a2a4043a259612db18e52575a98160af56be3ac8b50ca88e6c3b588ed68ac6c8"


def load(name,pin):
    path=HERE/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unregistered helper")
    return runpy.run_path(str(path))


c=load("contract.py",CONTRACT)
device=load("launch.py",LAUNCH)
s,g,kv,lib,N,ORDER,ARMS=(c[k] for k in ("s","g","kv","lib","N","ORDER","ARMS"))
check,digest,encode,bounded,valid=(c[k] for k in ("check","digest","encode","bounded","valid"))
write=device["sync_write"]
METRICS=("ttft_s","first_text_s","forced_completion_s","decode_tps","sampled_peak_gib")


def comparison(rows):
    pair={row["arm"]:row for row in rows}
    ref,native=(pair[k] for k in ARMS)
    check(ref["case"]==native["case"] and ref["audit"]==native["audit"],"invalid pairing")
    item=dict(case=ref["case"],audit=ref["audit"],reference_index=ref["index"],
              native_index=native["index"],matched_ids=ref["ids_sha256"]==native["ids_sha256"],
              matched_through_stop=ref["through_stop_sha256"]==native["through_stop_sha256"])
    if ref["audit"]:
        item.update(matched_prefill=ref["cache"]["prefill_sha256"]==native["cache"]["prefill_sha256"],
                    matched_final=ref["cache"]["final_sha256"]==native["cache"]["final_sha256"])
    else:
        item.update(ttft_win=native["ttft_s"]<ref["ttft_s"],
                    ttft_saved_s=ref["ttft_s"]-native["ttft_s"],
                    forced_saved_s=ref["forced_completion_s"]-native["forced_completion_s"],
                    peak_delta_gib=native["sampled_peak_gib"]-ref["sampled_peak_gib"])
    return item


def summarize(rows,pairs,failures):
    audits=[x for x in pairs if x["audit"]]
    timed=[x for x in pairs if not x["audit"]]
    successful=[x for x in rows if not x["failures"]]
    metrics={}
    for key in METRICS:
        readings=[(rows[x["reference_index"]][key],rows[x["native_index"]][key]) for x in timed]
        if readings and all(a is not None and b is not None for a,b in readings):
            left,right=map(sum,zip(*readings))
            metrics[key]=dict(reference_mean=left/len(readings),native_mean=right/len(readings),
                              native_over_reference=right/left)
    complete=len(rows)==16 and not failures
    wins=sum(p["ttft_win"] for p in timed)
    return dict(audit_pairs=len(audits),timed_pairs=len(timed),matched_ids=sum(x["matching_ids"] for x in rows),
                compared_ids=64*len(rows),checked_processes=len(successful),matched_active_pairs=sum(
                    p["matched_prefill"] and p["matched_final"] for p in audits),
                matched_through_stop_pairs=sum(x["matched_through_stop"] for x in pairs),
                stopped_before_limit=sum(x["stop_id"] is not None for x in rows),
                peak_gib=max((x["sampled_peak_gib"] for x in rows),default=None),
                confirmed_exit_misses=sum(x["confirmed_exit_misses"] for x in rows),
                ttft_wins=wins,timed_pair_metrics=metrics,
                faster_screen=complete and wins==4 and
                    metrics["forced_completion_s"]["native_over_reference"]<=1)


class Study(s["Screen"]):
    def __init__(self,tokenizer,screen):
        old=c["Prior"](tokenizer,screen)
        self.old,self.data,self.tok,self.lib,self.profile=old,old.data,old.tok,lib,"k32"
        self.jobs=[c["job"](i,old) for i in range(len(ORDER))]

    def plan(self,binary,stage_pin):
        check(valid(binary) and binary not in self.old.blocked and valid(stage_pin) and
              stage_pin!=s["STAGES"]["k32"],"new single-binary stage required")
        return dict(schema=1,runner=digest(Path(__file__).read_bytes()),contract=CONTRACT,launcher=LAUNCH,
                    verifier=c["AUDIT"],screen=self.old.binding,stage=stage_pin,
                    stage_parent=s["STAGES"]["k32"],m5_parent=c["M5"],binary=binary,
                    objects=self.old.objects,build_inputs=digest(encode(dict(stage=stage_pin,objects=self.old.objects))),
                    checkpoint=kv["CHECKPOINT"],inputs=lib["assets"]["inputs_sha256"],
                    host=lib["classic"]["HOST"],power="AC Power",max_gap_s=g["MAX_GAP"],jobs=self.jobs,
                    rules="Fresh isolated processes. Stop on failed attempt, invalid route or measurement, "
                    "anchor ID drift, mismatched active planes, foreign marker or sampled peak >=12 GiB. "
                    "Require all four timed TTFT wins and no mean 64-ID completion regression. No release.")

    def registered(self,root,pin):
        check(valid(pin) and root.is_dir() and not root.is_symlink(),"study identity")
        raw=bounded(root/"plan.json",pin)
        actual=lib["parse"](raw)
        expected=self.plan(actual["binary"],actual["stage"])
        check(raw==encode(expected),"registration drift")
        return expected

    def observation(self,kept,trace,j,binary,prev,end):
        t=dict(trace)
        route=t.pop("route")
        check(encode(t.pop("exit_code"))==b"0\n","process exit")
        check(t.pop("stderr_sha256")==digest(b"M5_K32 "+encode(route)),"diagnostic hash")
        proof=c["sidecar"](route,j)
        row,proc,stop=self.validate(kept,t,j,binary,prev,end)
        name=j["name"]
        _,case,anchor,old=self.data[N,name]
        ids=row["token_ids"]
        score=c["score"](self.tok,name,case,ids)
        changed=next((i for i,(x,y) in enumerate(zip(anchor,ids,strict=True)) if x!=y),None)
        problems=[]
        if changed is not None:
            problems.append("anchor_predictions")
        if score!=old["score"]:
            problems.append("anchor_score_or_sequence")
        if score["foreign_marker"]:
            problems.append("foreign_ticket")
        if proc["sampled_peak_bytes"]>=c["LIMIT"]:
            problems.append("sampled_peak_at_or_above_12_gib")
        item=dict(score,index=j["index"],arm=j["arm"],case=name,audit=j["audit"],cache=proof,
                  prior_index=old["index"],matched_anchor=changed is None,first_changed_index=changed,
                  matching_ids=sum(x==y for x,y in zip(ids,anchor,strict=True)),
                  matched_through_stop=score["through_stop_sha256"]==old["score"]["through_stop_sha256"],
                  failures=problems,samples=proc["samples"],sampled_peak_gib=proc["sampled_peak_bytes"]/g["GIB"],
                  confirmed_exit_misses=proc["possible_exit_polls"],allocation_bytes=row["kv_allocated_bytes"],
                  footprint_peak_bytes=row["phys_footprint_peak_bytes"],resident_bytes=row["resident_bytes"])
        if not j["audit"]:
            item.update(ttft_s=row["ttft_s"],first_text_s=row["first_text_s"],
                        forced_completion_s=s["whole"](row),decode_tps=row["decode_tps"])
        return item,route["active_kv"],stop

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
        first=None
        for j in self.jobs:
            i=j["index"]
            attempt,result,trace=[f"{i:02}.{k}.json" for k in ("attempt","result","trace")]
            if attempt not in names:
                break
            check(not failures,"continued after a failed attempt")
            check(read(attempt)==encode(dict(index=i,plan=pin,previous=prev)),"changed attempt chain")
            cursor+=1
            if trace not in names:
                if result in names:
                    # An interrupted write can leave only the redacted stdout.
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
                      "failure receipt")
                failures.append(dict(index=i,reasons=[phase],exit_code=code))
                break
            item,cache,end=self.observation(read(result),t,j,plan["binary"],prev,end)
            rows.append(item)
            if i%2==0:
                first=cache
            else:
                if j["audit"]:
                    try:
                        kv["compare"](first,cache)
                    except ValueError as exc:
                        item["failures"].append(str(exc))
                pairs.append(comparison(rows[-2:]))
            if item["failures"]:
                failures.append(dict(index=i,reasons=item["failures"]))
            prev=digest(raw)
        check(names==set(files),"incomplete, extra or reordered receipts")
        return rows,pairs,failures,files,prev,cursor,end

    def replay(self,root,pin,partial=False,evidence=None):
        rows,pairs,failures,files,_,cursor,_=self.collect(root,pin)
        check(cursor>0 and (partial or cursor==len(self.jobs)),"incomplete run, use --partial")
        receipt=digest(encode(files))
        check(evidence is None or receipt==evidence,"evidence drift")
        summary=summarize(rows,pairs,failures)
        if partial:
            summary["faster_screen"]=False
        return dict(summary,plan_sha256=pin,evidence_sha256=receipt,prior=self.old.binding,attempts=cursor,
                    processes=len(rows),complete=not partial and cursor==16 and not failures,partial=partial,
                    failures=failures,rows=rows,pairs=pairs,release_qualified=False,
                    scope="Four previously seen 32K requests, each timed once per mode. First stop derived "
                    "from fixed 64-ID output. No timing from cache audits, natural generation or tail guarantee.")

    def seal(self,root,pin,out,partial=False,evidence=None):
        report=self.replay(root,pin,partial,evidence)
        check(report["complete"] or partial and report["failures"],"only a completed or stopped study can seal")
        _,_,_,files,_,_,_=self.collect(root,pin)
        check(digest(encode(files))==report["evidence_sha256"] and
              root.resolve() not in out.resolve().parents,"source changed or nested export")
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        for name,h in files.items():
            write(out/name,bounded(root/name,h))
        check(encode(self.replay(out,pin,partial,report["evidence_sha256"]))==encode(report),"copy changed")
        return report


def run(study,root,pin,index,cli,model):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 queue required")
    check(lib["driver"]["platform"]()==lib["classic"]["HOST"] and shutil.disk_usage(root).free>10*g["GIB"],
          "wrong host or low storage")
    plan=study.registered(root,pin)
    _,_,failures,_,prev,cursor,end=study.collect(root,pin)
    check(not failures and cursor==index and 0<=index<len(ORDER),"started, failed or out-of-order trial")
    def attest():
        check(device["build"](c,cli,plan["stage"],study.old)==plan["binary"],"changed binary or stage")
    attest()
    j=plan["jobs"][index]
    stem=f"{index:02}"
    write(root/(stem+".attempt.json"),encode(dict(index=index,plan=pin,previous=prev)))
    state=dict(phase="prepare",code=None)
    try:
        with TemporaryDirectory(prefix="k32-trial-") as tmp:
            kept,trace=device["capture"](c,study,model,cli,j,plan["binary"],prev,Path(tmp),state)
        state["phase"]="stage"
        attest()
        state["phase"]="verify"
        study.observation(kept,trace,j,plan["binary"],prev,end)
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
    parser.add_argument("--stage-pin")
    parser.add_argument("--cli",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--index",type=int,choices=range(16))
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--evidence")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    if args.mode!="init" and not valid(args.pin):
        parser.error("external plan --pin required")
    if args.mode in ("init","run") and (not args.cli or args.partial or args.evidence):
        parser.error("init/run require --cli and no replay flags")
    if args.mode=="init" and not valid(args.stage_pin):
        parser.error("supply the externally registered --stage-pin")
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
        binary=device["build"](c,args.cli.absolute(),args.stage_pin,study.old)
        raw=encode(study.plan(binary,args.stage_pin))
        args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(args.root/"plan.json",raw)
        print(digest(raw))
    elif args.mode=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        run(study,args.root,args.pin,args.index,args.cli.absolute(),model)
    else:
        args_common=(args.partial,args.evidence)
        if args.mode=="seal":
            result=study.seal(args.root,args.pin,args.out,*args_common)
        else:
            result=study.replay(args.root,args.pin,*args_common)
        print(json.dumps(result,indent=2,allow_nan=False))
        if result["failures"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
