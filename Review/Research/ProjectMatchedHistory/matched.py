"""Audit conditional next-ID proposals. No free-generation score. Only run starts a probe."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory


HERE=Path(__file__).resolve().parent
REPLAY="5fd228bbe0444194e96cdc63f08a594a88384957c54d1a8e9d20bd4ce3b915be"
SOURCE="b1efaff68c85d68ebbb4c363eb60cbc6f7c568fb1989d2471acaa1aa0e712032"
STAGES={"g64":"a729120007cf6f2116bf4c8bc5994b769eedc1eb334b4b8b7d40d13cf9c12e08",
        "k32":"c6c7341120658e833b8cf2dac891ab6aa7957f43c0eca895c44b8440f7c624e1"}
EXPECTED={"archive_dictionary":(5,56),"archive_logbook":(1,49),"agent_a":(5,28),"chat":(1,28)}
STOPS=(151643,151645)
PREFIX=b"MATCHED "


def load(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unregistered source")
    return runpy.run_path(str(path))


base=load(HERE.parent/"ProjectNativeWidthCheck/width.py",REPLAY)
src=load(HERE/"stage.py",SOURCE)
check,valid,bounded,encode,digest,lib,g,c,device,write,N,ARMS=(base[k] for k in
    ("check","valid","bounded","encode","digest","lib","g","c","device","write","N","ARMS"))
ORDER=[(name,k) for name,k in base["ORDER"] if name in EXPECTED]


def teacher(tok,name,case):
    if name in lib["NAMES"]:
        labels=case["field_names"]
        values=case["expected"]
    else:
        prior=lib["quality"]["prior"]
        numbers,order=prior["records_for_seed"](case["seed"])
        labels=[prior["NAMES"][i] for i in order]
        check(labels==case["request_order"],"station order")
        values=[numbers[i] for i in order]
    text=" ".join(values)
    ids=tok.encode(text,add_special_tokens=False).ids
    check(len(labels)==len(values) in (4,8) and len(ids)==7*len(labels)-1 and
          tok.decode(ids)==text and all(t==220 if i%7==6 else 15<=t<=24 for i,t in enumerate(ids)),
          "teacher shape")
    check(digest(encode(ids))==src["HISTORY"][name],"unexpected teacher input")
    return ids,labels


def correct(i,t,forced):
    return t==forced[i] if i<len(forced) else t in STOPS


def first_error(anchor,forced):
    check(lib["valid_ids"](anchor,64),"unassisted anchor")
    return next((i for i in range(len(forced)+1) if not correct(i,anchor[i],forced)),None)


def assess(proposals,anchor,forced,labels):
    """The greedy value at the first mismatch is still reached on a shared prefix."""
    n=len(forced)
    check(n==7*len(labels)-1 and len(set(labels))==len(labels) and n in (27,55) and
          lib["valid_ids"](forced,n) and all(t==220 if i%7==6 else 15<=t<=24 for i,t in enumerate(forced))
          and lib["valid_ids"](proposals,n+1),"conditional stream")
    bad=first_error(anchor,forced)
    shared=(n if bad is None else bad)+1
    drift=next((i for i in range(shared) if proposals[i]!=anchor[i]),None)
    masks={k:[] for k in ("digit","separator","terminal")}
    misses=[]
    for i,t in enumerate(proposals):
        role="terminal" if i==n else "separator" if forced[i]==220 else "digit"
        ok=correct(i,t,forced)
        masks[role].append(ok)
        if not ok:
            kind="stop" if t in STOPS else "digit" if 15<=t<=24 else "space" if t==220 else "other"
            misses.append(dict(index=i,role=role,proposal_kind=kind,
                     field=labels[i//7] if role!="terminal" else None,
                     digit=i%7+1 if role=="digit" else None))
    return dict(prior_first_error=bad,prior_ids_required=shared,first_anchor_drift=drift,
                matched_prior=drift is None,terminal_stop=masks["terminal"][0],
                terminal_id=proposals[-1],premature_stop_indices=[i for i,t in enumerate(proposals[:-1])
                                                                  if t in STOPS],
                conditional={k:dict(matches=sum(v),tested=len(v)) for k,v in masks.items()},
                misses=misses)


def compare(left,right):
    check(left["case"]==right["case"] and left["history_sha256"]==right["history_sha256"]
          and left["prompt_sha256"]==right["prompt_sha256"]
          and (left["arm"],right["arm"])==ARMS,"unmatched histories")
    n=left["supplied_count"]
    check(n==right["supplied_count"],"history length")
    classifications={}
    for row in (left,right):
        classifications[row["arm"]]={x["index"] for x in row["misses"]}
    shared=min(left["prior_ids_required"],right["prior_ids_required"])
    groups={}
    post={}
    for i,(x,y) in enumerate(zip(left["proposals"],right["proposals"],strict=True)):
        role="terminal" if i==n else "separator" if i%7==6 else "first_digit" if i%7==0 else "later_digit"
        a,b=(i not in classifications[k] for k in ARMS)
        for table in ((groups,post) if i>=shared else (groups,)):
            counts=table.setdefault(role,dict(both=0,neither=0,g64_only=0,k32_only=0,different=[]))
            if x!=y:
                counts["different"].append(i)
            counts["both" if a and b else "neither" if not a and not b else "g64_only" if a else "k32_only"]+=1
    return dict(case=left["case"],g64_index=left["index"],k32_index=right["index"],by_role=groups,
                shared_unassisted_count=shared,after_first_correction=post,
                first_correction_index={r["arm"]:r["prior_first_error"] for r in (left,right)})


def receipt(j):
    count=j["supplied_count"]
    return dict(schema=1,mode="matched",profile=j["arm"],prompt_sha256=j["prompt_file_sha256"],
                teacher_sha256=j["history_sha256"],echo_sha256=j["history_sha256"],prompt_rows=N,
                cursors=list(range(N+1,N+count+1)),limit_per_call=2,native_calls=count,reused=0)


def stderr(raw,j):
    obj=receipt(j)
    check(raw==PREFIX+encode(obj),"missing echo, wrong cursor, route or diagnostics")
    return obj


def build(path,k,prior):
    check(path.name=="oscilla" and path.is_file() and not path.is_symlink() and os.access(path,os.X_OK),
          "expected separate probe")
    root=path.parent
    stage=lib["parse"](bounded(root/"stage.json",STAGES[k]))
    prompts={f"{N}/{name}":digest(prior.data[N,name][0]) for name in EXPECTED}
    lib["fields"](stage,"diagnostic stage",mode="conditional_next_id",profile=k,prompts=prompts,
                  matched_parent=src["OLD"][k],teacher_sha256=src["HISTORY"],kv_bits=4,
                  kv_group_size=base["WIDTH"][k],row_bytes=base["ROW"][k])
    for name,h in stage["output"].items():
        check(not Path(name).is_absolute() and ".." not in Path(name).parts and
              (root/name).resolve()==root.resolve()/name,"unexpected source")
        bounded(root/name,h)
    check(bounded(root/"build-inputs.json")==encode(dict(stage=STAGES[k],objects=prior.objects)),
          "changed linked libraries")
    stamp=sha256()
    with path.open("rb") as binary:
        for chunk in iter(lambda:binary.read(1<<20),b""):
            stamp.update(chunk)
    return stamp.hexdigest()


class Study:
    registered=base["Study"].registered
    seal=base["Study"].seal

    def __init__(self,tokenizer,screen):
        old=base["Prior"](tokenizer,screen)
        self.old,self.tok=old,old.tok
        self.data,self.teachers,self.jobs={},{},[]
        for i,(name,arm) in enumerate(ORDER):
            row=old.data[N,name]
            if name not in self.teachers:
                self.teachers[name]=teacher(old.tok,name,row[1])
            ids,labels=self.teachers[name]
            self.data[N,name]=row
            anchor,prior=old.anchors[name,arm]
            bad=first_error(anchor,ids)
            same=(bad if bad is not None else len(ids))+1
            check(same==EXPECTED[name][ARMS.index(arm)] and prior["index"]==10+(i^1),"unknown anchor")
            self.jobs.append(dict(index=i,n=N,name=name,arm=arm,prior_index=prior["index"],
                prior_ids_sha256=prior["score"]["ids_sha256"],prior_first_error=bad,check_ids=same,
                prompt_file_sha256=digest(row[0]),history_sha256=digest(encode(ids)),supplied_count=len(ids),
                labels=labels,allocated=33792*base["ROW"][arm],env={},
                command=["probe",name+".ids.json","--kv-bits","4","--matched-history","teacher.json"]))

    def plan(self,pins):
        check(set(pins)==set(ARMS) and all(valid(x) and x not in self.old.blocked for x in pins.values()) and
              len(set(pins.values()))==2,"two new distinct executables required")
        return dict(schema=1,runner=digest(Path(__file__).read_bytes()),helper=REPLAY,source=SOURCE,stage=STAGES,
                    screen=self.old.binding,registered_cli=pins,objects=self.old.objects,
                    checkpoint=lib["assets"]["checkpoint_sha256"],inputs=lib["assets"]["inputs_sha256"],
                    host=lib["classic"]["HOST"],power="AC Power",max_gap_s=g["MAX_GAP"],jobs=self.jobs,
                    policy="Compare conditional greedy choices only. Verify previous IDs through the first "
                    "wrong token inclusive, or through the ordinary stop. Every actual next token uses the "
                    "correct preceding answer prefix. No free-answer, timing or release claim.")

    def response(self,row,j):
        check(set(row)=={"kind","proposals","supplied_count","text","prompt_ids","duration_ns","kv_group_size",
             "kv_allocated_bytes","phys_footprint_peak_bytes","resident_bytes"},"unexpected probe payload")
        lib["fields"](row,"diagnostic",kind="conditional_next_id",prompt_ids=None,text=None,
             supplied_count=j["supplied_count"],kv_group_size=base["WIDTH"][j["arm"]],
             kv_allocated_bytes=j["allocated"])
        check(lib["valid_ids"](row["proposals"],j["supplied_count"]+1) and
             type(row["duration_ns"]) is int and 0<row["duration_ns"]<g["TTL"]*10**9,"invalid proposal payload")
        for k in ("phys_footprint_peak_bytes","resident_bytes"):
            check(type(row[k]) is int and 0<row[k]<=lib["classic"]["HOST"]["ram"],"invalid process counter")
        return row["duration_ns"]/1e9

    def observation(self,raw,t,j,prev,end,pins):
        row=lib["parse"](raw)
        duration=self.response(row,j)
        trace=dict(t)
        log=PREFIX+encode(trace.pop("route"))
        stderr(log,j)
        check(trace.pop("stderr_sha256")==digest(log) and encode(trace.pop("exit_code"))==b"0\n"
              and set(trace)==lib["TRACE"],"diagnostic trace")
        lib["fields"](trace,"trial",index=j["index"],previous_sha256=prev,result_sha256=digest(raw),
                      preflight_swapouts=0,checkpoint_sha256=lib["assets"]["checkpoint_sha256"])
        arm,name=j["arm"],j["name"]
        proc=lib["classic"]["process"](trace,j["command"],pins[arm],duration)
        stamps=[0]+[x["seconds"] for x in trace["samples"]]+trace["missed"]+[proc["elapsed_s"]]
        check(type(trace["spawn_ns"]) is int and trace["spawn_ns"]>end and proc["power"]=="AC Power" and
              proc["elapsed_s"]<=g["TTL"] and type(trace["exit_poll"]) is bool and proc["samples"]>=2 and
              proc["missed_polls"]==proc["possible_exit_polls"]==int(trace["exit_poll"]) and
              max(b-a for a,b in zip(stamps,stamps[1:]))<=g["MAX_GAP"] and
              (not trace["exit_poll"] or stamps[-1]-stamps[-2]<.5),"process or sampling guard")
        check(all(lib["classic"]["estimate"](x)==lib["driver"]["estimate"](x)["estimated_resident_bytes"]
                  for x in trace["samples"]),"resident calculation")
        ids=row["proposals"]
        outcome=assess(ids,self.old.anchors[name,arm][0],*self.teachers[name])
        problems=[]
        if not outcome["matched_prior"]:
            problems.append("unassisted_prefix_drift")
        if proc["sampled_peak_bytes"]>=12*g["GIB"]:
            problems.append("sampled_memory_limit")
        # Proposals are not a generated reply. Still reject an unrelated marker even across steps.
        session=self.data[N,name][1].get("session")
        if any(v in self.tok.decode(ids,skip_special_tokens=False)
               for k,v in lib["work"]["SECRETS"].items() if k!=session):
            problems.append("unrelated_private_marker")
        result=dict(outcome,index=j["index"],case=name,arm=arm,prior_index=j["prior_index"],
                    history_sha256=j["history_sha256"],prompt_sha256=j["prompt_file_sha256"],
                    supplied_count=j["supplied_count"],proposals=ids,failures=problems,
                    samples=proc["samples"],confirmed_exit_misses=proc["possible_exit_polls"],
                    sampled_peak_gib=proc["sampled_peak_bytes"]/g["GIB"])
        return result,trace["spawn_ns"]+round(trace["wall_s"]*1e9)

    def collect(self,root,pin):
        plan=self.registered(root,pin)
        files={"plan.json":pin}
        names={p.name for p in root.iterdir()}
        def read(name):
            raw=bounded(root/name)
            files[name]=digest(raw)
            return raw
        prev,end=pin,self.old.after
        cursor=0
        rows,pairs,failures=[],[],[]
        for j in self.jobs:
            i=j["index"]
            attempt,result,trace=[f"{i:02}.{suffix}.json" for suffix in ("attempt","result","trace")]
            if attempt not in names:
                break
            check(not failures,"continued after failure")
            check(read(attempt)==encode(dict(index=i,plan=pin,previous=prev)),"attempt drift")
            cursor+=1
            if trace not in names:
                if result in names:
                    self.response(lib["parse"](read(result)),j)
                failures.append(dict(index=i,reasons=["incomplete_attempt"]))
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
            item,end=self.observation(read(result),t,j,prev,end,plan["registered_cli"])
            rows.append(item)
            if item["failures"]:
                failures.append(dict(index=i,reasons=item["failures"]))
            elif i%2:
                pair={r["arm"]:r for r in rows[-2:]}
                pairs.append(compare(pair["g64"],pair["k32"]))
            prev=digest(raw)
        check(names==set(files),"unexpected or missing files")
        return rows,pairs,failures,files,prev,cursor,end

    def replay(self,root,pin,partial=False,evidence=None):
        rows,pairs,failures,files,_,cursor,_=self.collect(root,pin)
        check(cursor>0 and (partial or cursor==len(ORDER)),"incomplete trial, use --partial")
        receipt=digest(encode(files))
        check(evidence is None or receipt==evidence,"receipt drift")
        complete=not partial and len(pairs)==4 and not failures
        return dict(plan_sha256=pin,evidence_sha256=receipt,prior=self.old.binding,attempts=cursor,
                    processes=len(rows),partial=partial,complete=complete,failures=failures,rows=rows,pairs=pairs,
                    release_qualified=False,conditional_only=True,
                    scope="Greedy next-ID proposals given correct preceding digits and separators. "
                          "Four selected seen requests. No free-generation, timing or deployment decision.")


def observed_exit(study,j,child,path):
    try:
        raw=bounded(path)
        study.response(lib["parse"](raw),j)
        return child.wait(timeout=.25)==0 and raw==bounded(path)
    except (OSError,ValueError,KeyError,TypeError,subprocess.TimeoutExpired):
        return False


def builds(study,paths):
    return {arm:build(paths[arm],arm,study.old) for arm in ARMS}


def run(study,root,pin,index,paths,model):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 queue required")
    check(lib["driver"]["platform"]()==lib["classic"]["HOST"] and shutil.disk_usage(root).free>10*g["GIB"],
          "wrong host or low storage")
    plan=study.registered(root,pin)
    _,_,failures,_,prev,cursor,end=study.collect(root,pin)
    check(not failures and cursor==index and 0<=index<len(ORDER),"failed or previously started index")
    def attest():
        check(builds(study,paths)==plan["registered_cli"],"changed build")
    attest()
    j=plan["jobs"][index]
    arm=j["arm"]
    stem=f"{index:02}"
    write(root/(stem+".attempt.json"),encode(dict(index=index,plan=pin,previous=prev)))
    state=dict(phase="prepare",code=None)
    adapter=dict(lib,observed_exit=lambda child,path:observed_exit(study,j,child,path))
    try:
        with TemporaryDirectory(prefix="conditional-next-id-") as tmp:
            folder=Path(tmp)
            path=folder/"teacher.json"
            write(path,encode(study.teachers[j["name"]][0]))
            bounded(path,j["history_sha256"])
            kept,t=device["capture"](dict(c,stderr=stderr,lib=adapter),study,model,paths[arm],j,
                                     plan["registered_cli"][arm],prev,folder,state)
            bounded(path,j["history_sha256"])
        state["phase"]="stage"
        attest()
        state["phase"]="verify"
        study.observation(kept,t,j,prev,end,plan["registered_cli"])
    except BaseException as exc:
        phase="interrupted" if isinstance(exc,(InterruptedError,KeyboardInterrupt)) else state["phase"]
        write(root/(stem+".trace.json"),encode(dict(index=index,previous=prev,failed_phase=phase,
                                                    exit_code=state["code"])))
        raise SystemExit(f"attempt {index} stopped at {phase}, use partial replay") from None
    write(root/(stem+".result.json"),kept)
    write(root/(stem+".trace.json"),encode(t))
    report=study.replay(root,pin,partial=True)
    print(json.dumps(dict(index=index,arm=arm,case=j["name"],failures=report["failures"])))
    if report["failures"]:
        raise SystemExit("stop on invalid evidence")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("init","run","replay","seal"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--screen",nargs=3,metavar=("DIR","PIN","EVIDENCE"),required=True)
    parser.add_argument("--g64",type=Path)
    parser.add_argument("--k32",type=Path)
    parser.add_argument("--tokenizer",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--index",type=int,choices=range(len(ORDER)))
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--evidence")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    if args.mode!="init" and not valid(args.pin):
        parser.error("external --pin required")
    if args.mode in ("init","run"):
        if not args.g64 or not args.k32 or args.partial or args.evidence:
            parser.error("init/run require --g64, --k32 and no replay flags")
        paths={k:getattr(args,k).absolute() for k in ARMS}
    if args.mode=="seal" and not args.out:
        parser.error("seal requires a new --out")
    if args.mode=="run":
        if args.index is None:
            parser.error("one --index per invocation")
        model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
        tokenizer=model/"tokenizer.json"
    else:
        if not args.tokenizer:
            parser.error("init and replay require --tokenizer")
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
        extra=args.partial,args.evidence
        if args.mode=="seal":
            report=study.seal(args.root,args.pin,args.out,*extra)
        else:
            report=study.replay(args.root,args.pin,*extra)
        print(json.dumps(report,indent=2,allow_nan=False))
        if report["failures"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
