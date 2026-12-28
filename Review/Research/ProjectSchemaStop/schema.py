"""Separate, descriptive stop-boundary study. Only run executes one queued device trial."""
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
PRIOR="c06a9ff746ea93a199c150513430bbc8b28e9ea3fe62c56e4cdccac72c9d4a99"
helper=HERE/"prior.py"
if helper.resolve()!=helper or sha256(helper.read_bytes()).hexdigest()!=PRIOR:
    raise ValueError("unregistered prior checker")
p=runpy.run_path(str(helper))
s,g,lib,stage,N,ARMS,CASES=(p[k] for k in ("s","g","lib","stage","N","ARMS","CASES"))
check,encode,digest,bounded,write,valid,stamp=(p[k] for k in ("check","encode","digest","bounded","write","valid","stamp"))
RECEIPTS={64:"3a6c9766b13383c1b39ebeff00930028a048dfa82137c33011e2ea851d17c56e",
          "k32":"643bf4622a5c29bd2a95df5617a46aa4a2ecb9833cace1d35fe5007e0963a11f"}
# Reverse both profile and within-profile order between the two documents.
SCHEDULE=[(name,arm,mode) for i,name in enumerate(CASES)
          for arm in (ARMS if i==0 else ARMS[::-1])
          for mode in (("on","shadow") if i==0 else ("shadow","on"))]
STOPS=(151643,151645)
COUNT,WIDTH=8,6
CUT=(COUNT-1)*(WIDTH+1)-1


def shape(ids,count):
    return len(ids)==count*(WIDTH+1)-1 and all(
        x==220 if i%(WIDTH+1)==WIDTH else 15<=x<=24 for i,x in enumerate(ids))


def decision(prefix,raw,mode):
    check(type(raw) is int and 0<=raw<151936 and mode in ("shadow","on"),"raw prediction or mode")
    eligible=raw in STOPS and shape(prefix,COUNT-1)
    changed=eligible and mode=="on"
    return dict(count=COUNT,width=WIDTH,mode=mode,calls=[CUT+1,64-CUT],prefix_ids=CUT,
                eligible=eligible,raw_id=raw,selected_id=220 if changed else raw,replaced=changed,
                consumed_rows=[N+CUT,N+63])


def score(tok,name,case,ids):
    # Expected codes enter only the independent, post-run grader.
    official,_,answer=lib["evaluate"](tok,name,case,ids)
    prior=lib["quality"]["prior"]
    values,order=prior["records_for_seed"](case["seed"])
    targets={prior["NAMES"][i]:values[i] for i in order}
    check(list(targets)==case["request_order"],"request order drift")
    detail=s["grade"](tok,ids,official,targets,answer)
    end=official["visible_ids"]
    streams=(answer,tok.decode(ids),tok.decode(ids,skip_special_tokens=False))
    foreign=any(marker in text for marker in lib["work"]["SECRETS"].values() for text in streams)
    return dict(fields=official["fields"],correct=official["correct_positions"],exact=official["exact"],
                raw_slots=detail["raw_slot_correct"],format_ok=detail["format_ok"],visible=bool(answer),
                strict_list=shape(ids[:end],COUNT),stopped=end<64,visible_ids=end,
                stop_id=ids[end] if end<64 else None,foreign_marker=foreign,
                final_slot=official["diagnostics"]["raw_slot_kind"][case["request_order"][-1]],
                ids_sha256=official["predictions_sha256"])


def changes(tok,job,case,unassisted,row):
    """Classify a substitution against the same profile, including shadow drift after a stop."""
    ids=row["token_ids"]
    mode,name=job["mode"],job["case"]
    old=score(tok,name,case,unassisted)
    new=score(tok,name,case,ids)
    expected=decision(unassisted[:CUT],unassisted[CUT],mode)
    event=row["schema_stop"]
    diff=next((i for i,(u,v) in enumerate(zip(unassisted,ids,strict=True)) if u!=v),None)
    lost=[k for k,v in old["fields"].items() if v and not new["fields"][k]]
    gains=[k for k,v in new["fields"].items() if v and not old["fields"][k]]
    failures=[]
    if encode(event)!=encode(expected) or ids[:CUT]!=unassisted[:CUT]:
        failures.append("boundary_or_prefix_drift")
    if not expected["replaced"] and diff is not None:
        failures.append("shadow_drift" if mode=="shadow" else "unrequested_change")
    if expected["replaced"]:
        if diff!=CUT or ids[CUT]!=220:
            failures.append("incorrect_intervention")
        if not new["stopped"] or not new["strict_list"]:
            failures.append("invalid_completion")
        if new["final_slot"]!="correct":
            failures.append("last_field_"+new["final_slot"])
    if lost or any(v and not new["raw_slots"][k] for k,v in old["raw_slots"].items()):
        failures.append("field_loss")
    for k in ("exact","format_ok","visible","strict_list","stopped"):
        if old[k] and not new[k]:
            failures.append("lost_"+k)
    if old["foreign_marker"] or new["foreign_marker"]:
        failures.append("foreign_marker")
    return dict(event=event,unassisted=old,observed=new,first_changed_index=diff,gained=gains,lost=lost,
                failures=failures)


class Study(s["Screen"]):
    def __init__(self,tokenizer,screen):
        old=p["Prior"](tokenizer,screen)
        self.lib,self.tok,self.profile=lib,old.tok,"k32"
        self.previous=old
        self.data,self.jobs={},[]
        for i,(name,arm,mode) in enumerate(SCHEDULE):
            prompt,case,_,_=old.data[N,name]
            ids,source=old.controls[name,arm]
            key=f"{name}_{mode}"
            # History keys use (N, key, arm). The prompt is identical across profiles.
            self.data[N,key]=(prompt,case,None,None)
            self.jobs.append(dict(index=i,case=name,name=key,n=N,mode=mode,group=arm,prior=source,
                command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64",
                         "--list",str(COUNT),str(WIDTH),"--stop",mode],
                prompt_file_sha256=digest(prompt),allocated=33792*(46080 if arm==64 else 48640)))

    def builds(self,paths):
        pins={}
        for arm,path in paths.items():
            check(path.name=="oscilla" and path.is_file() and not path.is_symlink() and
                  os.access(path,os.X_OK),"expected private probe")
            root=path.parent
            receipt=RECEIPTS[arm]
            src=lib["parse"](bounded(root/"stage.json",receipt))
            check(src["stop_parent"]==s["STAGES"][arm] and src["prompts"]==stage["PROMPTS"],"wrong source")
            for name,h in src["output"].items():
                bounded(root/name,h)
            check(bounded(root/"build-inputs.json")==encode(dict(stage=receipt,objects=self.previous.objects)),
                  "different Release objects")
            h=sha256()
            with path.open("rb") as f:
                for block in iter(lambda:f.read(1<<20),b""):
                    h.update(block)
            pins[str(arm)]=h.hexdigest()
        return pins

    def plan(self,pins):
        old=self.previous
        check(set(pins)=={"64","k32"} and len(set(pins.values()))==2 and
              all(valid(b) and b not in old.blocked for b in pins.values()),"two separate diagnostic builds")
        return dict(schema=1,runner=digest(Path(__file__).read_bytes()),prior_checker=PRIOR,
                    generator=p["STAGE"],screen_checker=p["SCREEN"],screen=old.binding,
                    stages={str(k):v for k,v in RECEIPTS.items()},registered_cli=pins,objects=old.objects,
                    checkpoint=lib["assets"]["checkpoint_sha256"],inputs=lib["assets"]["inputs_sha256"],
                    host=lib["classic"]["HOST"],jobs=self.jobs,
                    policy="First stop after exactly seven space-delimited six-digit fields may become one space. "
                           "All other choices remain greedy. Stop at first harmful change. Descriptive only.")

    def registered(self,root,pin):
        check(valid(pin),"registration pin")
        raw=bounded(root/"plan.json",pin)
        plan=self.plan(lib["parse"](raw)["registered_cli"])
        check(raw==encode(plan),"registration drift")
        return plan

    def response(self,row,job):
        clean=dict(row)
        event=clean.pop("schema_stop")
        duration=super().response(clean,job)
        ids=clean["token_ids"]
        check(encode(event)==encode(decision(ids[:CUT],event["raw_id"],job["mode"])) and
              event["selected_id"]==ids[CUT],"inconsistent boundary trace")
        return duration

    def validate(self,kept,trace,job,binary,previous,end):
        return super().validate(kept,trace,job,binary,previous,max(end,self.previous.after))

    def replay(self,root,pin,partial=False,evidence=None):
        plan=self.registered(root,pin)
        count=len(list(root.glob("*.trace.json"))) if partial else 8
        check(0<count<=8,"missing measurements")
        records,receipt,_=self.history(root,pin,plan,count)
        check(evidence is None or receipt==evidence,"changed evidence")
        rows,failures,pairs=[],[],[]
        for j in self.jobs[:count]:
            check(not failures,"measurements continued past a failed check")
            name,arm,key=j["case"],j["group"],j["name"]
            row,proc=records[N,key,arm]
            ids=self.previous.controls[name,arm][0]
            item=changes(self.tok,j,self.data[N,key][1],ids,row)
            if proc["sampled_peak_bytes"]>=12*g["GIB"]:
                item["failures"].append("sampled_peak_at_or_above_12_gib")
            if item["failures"]:
                failures.append(dict(index=j["index"],reasons=item["failures"]))
            rows.append(dict(item,index=j["index"],case=name,group=arm,mode=j["mode"],prior=j["prior"],
                             input_sha256=j["prompt_file_sha256"],samples=proc["samples"],
                             sampled_peak_gib=proc["sampled_peak_bytes"]/g["GIB"],
                             confirmed_exit_misses=proc["possible_exit_polls"]))
            if len(rows)%2==0:
                off,on=sorted(rows[-2:],key=lambda x:x["mode"]=="on")
                check((off["case"],off["group"],off["mode"],on["mode"])==(name,arm,"shadow","on"),
                      "unpaired cases")
                ok=not off["failures"] and not on["failures"]
                pairs.append(dict(case=name,group=arm,verified=ok,eligible=on["event"]["eligible"],
                    intervened=on["event"]["replaced"],final_slot=on["observed"]["final_slot"],
                    unassisted_correct=off["observed"]["correct"],structured_correct=on["observed"]["correct"],
                    recovered_last_field=ok and on["event"]["replaced"] and on["observed"]["final_slot"]=="correct",
                    exact_gain=ok and on["observed"]["exact"] and not off["observed"]["exact"]))
        return dict(plan_sha256=pin,evidence_sha256=receipt,prior=self.previous.binding,processes=count,
                    complete=count==8 and not partial,partial=partial,failures=failures,rows=rows,pairs=pairs,
                    release_qualified=False,eligible_for_unseen=False,unassisted_scores_changed=False,
                    scope="Descriptive paired schema test only. Same two seen documents in each profile. "
                          "No unassisted recovery, timing, generalization or release claim.")


def run(study,root,pin,paths,index,model):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 lock required")
    check(lib["driver"]["platform"]()==lib["classic"]["HOST"] and shutil.disk_usage(root).free>10*g["GIB"],
          "host or storage")
    plan=study.registered(root,pin)
    pins=study.builds(paths)
    check(pins==plan["registered_cli"],"build drift")
    if index:
        check(not study.replay(root,pin,partial=True)["failures"],"previous failure")
    _,_,prev=study.history(root,pin,plan,index)
    j=plan["jobs"][index]
    arm=j["group"]
    write(root/f"{index:02}.attempt.json",encode(dict(plan=pin,index=index,previous=prev)))
    with TemporaryDirectory(prefix="schema-stop-") as temp:
        kept,trace=g["capture"](study,paths[arm],model,j,pins[str(arm)],prev,Path(temp))
    check(study.builds(paths)==pins,"post-run build drift")
    write(root/f"{index:02}.result.json",kept)
    write(root/f"{index:02}.trace.json",encode(trace))
    report=study.replay(root,pin,partial=True)
    print(json.dumps(report["rows"][-1],allow_nan=False))
    check(not report["failures"],"stopped after adverse result, use partial replay")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("init","run","replay"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--screen",nargs=3,metavar=("DIR","PIN","EVIDENCE"),required=True)
    cli.add_argument("--tokenizer",type=Path)
    cli.add_argument("--g64",type=Path)
    cli.add_argument("--k32",type=Path)
    cli.add_argument("--index",type=int,choices=range(8))
    cli.add_argument("--pin")
    cli.add_argument("--partial",action="store_true")
    cli.add_argument("--evidence")
    args=cli.parse_args()
    os.umask(0o077)
    if args.mode!="init" and not valid(args.pin):
        cli.error("an externally recorded --pin is required")
    if args.mode!="replay":
        if not (args.g64 and args.k32) or args.partial or args.evidence:
            cli.error("init/run require --g64 and --k32 and no replay options")
        paths={64:args.g64.absolute(),"k32":args.k32.absolute()}
    if args.mode=="run":
        if args.index is None:
            cli.error("one --index per invocation")
        model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
        tokenizer=model/"tokenizer.json"
    else:
        if not args.tokenizer:
            cli.error("--tokenizer required")
        tokenizer=args.tokenizer
    study=Study(tokenizer,args.screen)
    if args.mode=="init":
        data=encode(study.plan(study.builds(paths)))
        args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(args.root/"plan.json",data)
        print(digest(data))
    elif args.mode=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        run(study,args.root,args.pin,paths,args.index,model)
    else:
        report=study.replay(args.root,args.pin,args.partial,args.evidence)
        print(json.dumps(report,indent=2,allow_nan=False))
        if report["failures"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
