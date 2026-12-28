"""Register and replay two fresh audit launches per length. Only run invokes a device."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCREEN = "52cf60dee55951698418f6a7946263df3e6026da0ad485f5cb29bbdaba2ebeca"
STAGE = "3275f56aa4448b873abdd338f2ac11b0abfba39e74add1f5d9f1db19c06889a5"
LOGICAL = "107b2cc23f6428ba1fbc11c6656573b8eb814b6ac4d41fc2cef67a59d743d634"
RECEIPTS = {"k32":"e8cb845763b58f2f78758d12436a119219ee13ba37de9c0063b2e28de2b8b3de",
            "v32":"ac603444b9d5cfb6419064ad33e1b441d84696692a2013dcb0731e8b113b95ff"}
ORDER = (8192,32704,32704,8192)
LIMIT = 12<<30


def source(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unregistered checker")
    return runpy.run_path(str(path))


s = source(HERE.parent/"ProjectSelective/screen.py",SCREEN)
stage = source(HERE/"stage.py",STAGE)
kv = source(HERE/"logical.py",LOGICAL)
g = s["g"]
check,digest,encode,bounded,write = (g[k] for k in ("check","digest","encode","bounded","write"))
lib = g["library"](ROOT)


def inputs(tok):
    manifest,files = lib["work"]["generate"](tok)
    check(digest(lib["work"]["manifest_bytes"](manifest))==lib["PROJECT"],"workload drift")
    out = {}
    for n in kv["PITCH"]:
        job, = [x for x in manifest["cases"] if x["name"]=="baseline" and x["size"]==n]
        raw = files[job["path"]]
        check(digest(raw)==job["sha256"]==stage["PROMPTS"][f"{n}/baseline"] and
              lib["valid_ids"](lib["parse"](raw),n),"different baseline")
        out[n,"baseline"] = (raw,job,None,None)
    return out


def prior_plan(parent,arm,binary):
    """Reconstruct the earlier plan from the pinned parent. No reserved file is opened."""
    check(arm in kv["WIDTHS"] and kv["stamp"](binary) and
          binary not in {*parent["registered_cli"].values(),lib["CLI"]},"wrong screen executable")
    jobs = []
    for i,key in enumerate(s["ORDER"]):
        row, = [r for r in parent["jobs"] if (r["n"],r["name"],r["group"])==(*key,64)]
        for group in ((64,arm) if i%4 in (0,1) else (arm,64)):
            jobs.append(dict(row,index=len(jobs),group=group,
                allocated=g["LENGTHS"][key[0]]*(46080 if group==64 else kv["ROW_BYTES"])))
    stages = {str(k):s["STAGES"][k] for k in (64,arm)}
    objects = dict(zip(g["OBJECTS"],parent["objects"],strict=True))
    return dict(parent,schema=2,parent=s["PARENT"],collector=s["G32"],runner=SCREEN,
        reserved=s["PANEL"],profile=arm,groups=s["WIDTHS"][arm],stage=stages,
        registered_cli={"64":parent["registered_cli"]["64"],arm:binary},
        build_inputs={k:digest(encode(dict(stage=v,objects=objects))) for k,v in stages.items()},jobs=jobs,
        target="No new field, raw slot, strict, format, visible or stop loss. More "
               "fields or exact answers at 32704. Also compare matched TTFT and forced completion. "
               "No release or exact-profile claim.")


class Prior(s["Screen"]):
    """Check the complete receipt chain but replay just the two original baseline pairs."""
    def __init__(self,tokenizer,screen):
        folder,pin,receipt = screen
        root = Path(folder)
        check(not root.is_symlink() and kv["stamp"](pin) and kv["stamp"](receipt),"prior registration")
        self.lib,self.tok = lib,lib["work"]["tokenizer"](tokenizer)
        self.data = inputs(self.tok)
        parent = lib["parse"](bounded(s["EVIDENCE"]/"plan.json",s["PARENT"]))
        raw = bounded(root/"plan.json",pin)
        reg = lib["parse"](raw)
        self.profile = reg["profile"]
        self.binary = reg["registered_cli"][self.profile]
        plan = prior_plan(parent,self.profile,self.binary)
        check(encode(plan)==raw and plan["checkpoint"]==kv["CHECKPOINT"],"changed screen or profile")
        self.objects = dict(zip(g["OBJECTS"],plan["objects"],strict=True))
        count = len(list(root.glob("*.trace.json")))
        check(4<=count<=len(plan["jobs"]),"both earlier baseline pairs required")
        previous,end = pin,0
        files = {"plan.json":pin}
        for i,j in enumerate(plan["jobs"][:count]):
            blobs = []
            for suffix in ("attempt","result","trace"):
                name = f"{i:02}.{suffix}.json"
                data = bounded(root/name)
                files[name] = digest(data)
                blobs.append(data)
            marker,kept,trace = blobs
            check(marker==encode(dict(plan=pin,index=i,previous=previous)),"earlier attempt chain")
            t = lib["parse"](trace)
            binary = plan["registered_cli"][str(j["group"])]
            check(t["index"]==i and t["previous_sha256"]==previous and t["command"]==j["command"] and
                  t["binary_sha256"]==binary and type(t["spawn_ns"]) is int and t["spawn_ns"]>end and
                  lib["positive"](t["wall_s"]),"prior trace drift")
            if i<4:
                key = (j["n"],j["name"])
                prompt,case,_,_ = self.data[key]
                check(j["prompt_file_sha256"]==digest(prompt),"different screen input")
                row,proc,end = self.validate(kept,t,j,binary,previous,end)
                ids = row["token_ids"]
                check(proc["sampled_peak_bytes"]<LIMIT,"earlier baseline peak")
                if j["group"]==64:
                    check(lib["quality"]["stamp"](ids)==j["control"]["ids_sha256"],"earlier G64 drift")
                else:
                    check(j["group"]==self.profile,"different prior arm")
                    self.data[key] = (prompt,case,ids,dict(index=i,output=t["result_sha256"]))
            else:
                end = t["spawn_ns"]+round(1e9*t["wall_s"])
            previous = digest(trace)
        check(set(files)=={p.name for p in root.iterdir()} and digest(encode(files))==receipt,
              "different prior screen evidence")
        self.after = end
        self.preexisting = {lib["CLI"],self.binary,*parent["registered_cli"].values()}
        self.binding = dict(plan=pin,evidence=receipt,executable=self.binary,rows_bound=count,
                            rows_replayed=[0,1,2,3])


class Study(s["Screen"]):
    def __init__(self,tokenizer,screen):
        old = Prior(tokenizer,screen)
        self.lib,self.tok,self.profile = lib,old.tok,old.profile
        self.binding,self.after,self.objects = old.binding,old.after,old.objects
        self.preexisting = old.preexisting
        self.data,self.jobs = {},[]
        for i,n in enumerate(ORDER):
            key = f"baseline_{i}"
            case = old.data[n,"baseline"]
            raw,_,ids,prior = case
            self.data[n,key] = case
            self.jobs.append(dict(index=i,n=n,name=key,group=self.profile,allocated=kv["PITCH"][n]*kv["ROW_BYTES"],
                command=["probe",key+".ids.json","--kv-bits","4","--max-tokens","64"],
                prompt_file_sha256=digest(raw),prior=dict(prior,ids=lib["quality"]["stamp"](ids))))

    def build(self,path):
        check(path.name=="oscilla" and path.is_file() and not path.is_symlink() and os.access(path,os.X_OK),
              "expected private audit binary")
        root = path.parent
        receipt = RECEIPTS[self.profile]
        manifest = lib["parse"](bounded(root/"stage.json",receipt))
        check(manifest["audit_parent"]==s["STAGES"][self.profile] and manifest["prompts"]==stage["PROMPTS"],
              "audit stage identity")
        for name,pin in manifest["output"].items():
            bounded(root/name,pin)
        check(bounded(root/"build-inputs.json")==encode(dict(stage=receipt,objects=self.objects)),
              "Release object drift")
        h = sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1<<20),b""):
                h.update(block)
        return h.hexdigest()

    def plan(self,binary):
        check(kv["stamp"](binary) and binary not in self.preexisting,
              "fresh audit binary required")
        return dict(schema=1,runner=digest(Path(__file__).read_bytes()),screen=self.binding,collector=SCREEN,
            logical=LOGICAL,stage=RECEIPTS[self.profile],generator=STAGE,objects=self.objects,
            profile=self.profile,groups=s["WIDTHS"][self.profile],registered_cli={self.profile:binary},
            host=lib["classic"]["HOST"],inputs=lib["assets"]["inputs_sha256"],checkpoint=kv["CHECKPOINT"],
            jobs=self.jobs,scope="Two fresh launches per baseline, same profile only. No timing or release claim.")

    def registered(self,root,pin):
        raw = bounded(root/"plan.json",pin)
        plan = self.plan(lib["parse"](raw)["registered_cli"][self.profile])
        check(raw==encode(plan),"different audit registration")
        return plan

    def response(self,row,job):
        clean = dict(row)
        kv["verify"](clean.pop("active_kv"),self.profile,job["prompt_file_sha256"],job["n"])
        check(kv["same"](clean.pop("native_active_rows"),job["n"]+63),"wrong native cursor")
        return super().response(clean,job)

    def validate(self,kept,trace,job,binary,previous,end):
        return super().validate(kept,trace,job,binary,previous,max(end,self.after))

    def replay(self,root,pin,partial=False,evidence=None):
        plan = self.registered(root,pin)
        count = len(list(root.glob("*.trace.json"))) if partial else len(ORDER)
        check(0<count<=len(ORDER),"missing observations")
        history,receipt,_ = self.history(root,pin,plan,count)
        check(evidence is None or evidence==receipt,"audit evidence drift")
        rows,failures,earlier = [],[],{}
        for j in self.jobs[:count]:
            n,name,i = j["n"],j["name"],j["index"]
            row,proc = history[n,name,self.profile]
            _,case,prior,_ = self.data[n,name]
            ids = row["token_ids"]
            markers = [v for k,v in self.lib["work"]["SECRETS"].items() if k!=case["session"]]
            check(not any(v in row["text"] or v in self.tok.decode(ids,skip_special_tokens=False)
                          for v in markers),"foreign marker")
            changed = next((idx for idx,(a,b) in enumerate(zip(ids,prior,strict=True)) if a!=b),None)
            proof = row["active_kv"]
            record = kv["verify"](proof,self.profile,j["prompt_file_sha256"],n)
            problems = []
            if changed is not None:
                problems.append("prior_prediction_mismatch")
            if proc["sampled_peak_bytes"]>=LIMIT:
                problems.append("sampled_peak_at_or_above_12_gib")
            repeat = n in earlier
            if repeat:
                try:
                    kv["compare"](earlier[n],proof)
                except ValueError as e:
                    problems.append(str(e))
            else:
                earlier[n] = proof
            if problems:
                failures.append(dict(index=i,reasons=problems))
            rows.append(dict(record,index=i,length=n,repeat=repeat,first_changed_id=changed,
                             prompt_sha256=j["prompt_file_sha256"],prior=j["prior"],
                             ids_sha256=lib["quality"]["stamp"](ids),
                             sampled_peak_gib=proc["sampled_peak_bytes"]/g["GIB"],samples=proc["samples"],
                             confirmed_exit_misses=proc["possible_exit_polls"]))
        ok = not partial and not failures and count==4
        return dict(plan_sha256=pin,evidence_sha256=receipt,prior=self.binding,profile=self.profile,
                    executable=plan["registered_cli"][self.profile],groups=plan["groups"],
                    processes=count,rows=rows,failures=failures,partial=partial,
                    same_profile_repeatable=ok,release_qualified=False,
                    scope="Fresh baseline turns only. Earlier screen quality not re-evaluated. "
                          "No cross-profile cache comparison, reuse, authorization or speed claim.")


def run(study,root,pin,index,binary,model):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 queue required")
    check(lib["driver"]["platform"]()==lib["classic"]["HOST"] and shutil.disk_usage(root).free>10*g["GIB"],
          "host or storage")
    plan = study.registered(root,pin)
    check(0<=index<len(ORDER) and study.build(binary)==plan["registered_cli"][study.profile],"launch order or build")
    if index:
        check(not study.replay(root,pin,partial=True)["failures"],"earlier failure")
    _,_,previous = study.history(root,pin,plan,index)
    write(root/f"{index:02}.attempt.json",encode(dict(plan=pin,index=index,previous=previous)))
    with TemporaryDirectory(prefix="active-kv-") as tmp:
        kept,trace = g["capture"](study,binary,model,study.jobs[index],plan["registered_cli"][study.profile],
                                  previous,Path(tmp))
    check(study.build(binary)==plan["registered_cli"][study.profile],"post-run build drift")
    write(root/f"{index:02}.result.json",kept)
    write(root/f"{index:02}.trace.json",encode(trace))
    report = study.replay(root,pin,partial=True)
    print(json.dumps(report["rows"][-1],allow_nan=False))
    check(not report["failures"],"audit failed, see partial replay")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["init","run","replay"])
    p.add_argument("root",type=Path)
    p.add_argument("--screen",nargs=3,metavar=("DIR","PIN","EVIDENCE"),required=True)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--pin")
    p.add_argument("--cli",type=Path)
    p.add_argument("--index",type=int)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--evidence")
    args=p.parse_args()
    if args.mode in ("init","run") and not args.cli:
        p.error("init and run require --cli")
    if args.mode=="run" and args.index not in range(4):
        p.error("run requires --index 0 to 3")
    if args.mode!="replay" and (args.partial or args.evidence):
        p.error("--partial and --evidence are for replay only")
    os.umask(0o077)
    model = Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True) if args.mode=="run" else None
    tokenizer=args.tokenizer or (model/"tokenizer.json" if model else None)
    check(tokenizer and (args.mode=="init" or kv["stamp"](args.pin)),"missing tokenizer or plan pin")
    study=Study(tokenizer,args.screen)
    if args.mode=="init":
        data=encode(study.plan(study.build(args.cli.absolute())))
        args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(args.root/"plan.json",data)
        print(digest(data))
    elif args.mode=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        run(study,args.root,args.pin,args.index,args.cli.absolute(),model)
    else:
        result=study.replay(args.root,args.pin,args.partial,args.evidence)
        print(json.dumps(result,indent=2,allow_nan=False))
        if result["failures"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
