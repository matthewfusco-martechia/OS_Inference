"""Conditional feedback on two authorized prompt files. Only run can launch a probe."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SPEC = "da1d2f36897967facec881ee421e88030d3c8cf6d20ad2dbabdeb660ec0dd4f4"
CROSS = "430e73b63fa4ba359b0e2baa1cd8f03ad7bfea104768cd8b1be540f4bdd24581"
OVERLAY = "9a26ef544852b0587437783de8ba4c55d711a9c13de474d0479458cbf642888a"
PREFIX = b"FEEDBACK "
N = 32704


def module(p,pin):
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed helper")
    return runpy.run_path(str(p))


F = module(HERE.parent/"ProjectMissAttribution/spec.py",SPEC)
X = module(HERE.parent/"ProjectCrossHistory/study.py",CROSS)
V = module(HERE/"overlay.py",OVERLAY)
M,L,lib,g,valid,check,digest,encode,bounded,write,parse,fields,bind = (X[k] for k in
    ("M","L","lib","g","valid","check","digest","encode","bounded","write","parse","fields","bind"))
DESIGN = V["DESIGN"]


def require_matched(report,anchor,pin,evidence):
    fields(report,"matched replay",complete=True,partial=False,conditional_only=True,attempts=8,
           processes=8,failures=[],release_qualified=False,plan_sha256=pin,evidence_sha256=evidence)
    fields(report["prior"],"K32-02",plan=L["OLD"],evidence=L["EVIDENCE"],rows_bound=18,rows_replayed=18)
    check(len(report["rows"])==8 and len(report["pairs"])==4,"incomplete parent")
    for i,r in enumerate(report["rows"]):
        case,arm = M["ORDER"][i]
        fields(r,"matched control",index=i,case=case,arm=arm,matched_prior=True,failures=[])
    r = report["rows"][3]
    fields(r,"logbook",prior_index=12,prior_first_error=48,prior_ids_required=49,
           prompt_sha256=X["src"]["PROMPTS"]["original"],history_sha256=M["src"]["HISTORY"]["archive_logbook"],
           supplied_count=55)
    check(lib["valid_ids"](r["proposals"],56) and r["proposals"][:49]==anchor[:49] and
          anchor[48]==151645,"matched parent lost original stop")


def prerequisites(tokenizer,matched,free):
    folder,pin,evidence = matched
    root = Path(folder)
    check(valid(pin) and valid(evidence) and root.is_dir() and not root.is_symlink(),"matched pins")
    refs,ids,base,order_report,after = X["published"]()
    old = M["Study"](tokenizer,(X["BANK"]/"k32-02/data",L["OLD"],L["EVIDENCE"]))
    parent = old.registered(root,pin)
    report = old.replay(root,pin,partial=False,evidence=evidence)
    require_matched(report,free["original"],pin,evidence)
    end = parse(bounded(root/"07.trace.json"))
    after = max(after,end["spawn_ns"]+round(end["wall_s"]*1e9))
    refs["matched"] = dict(pin=pin,evidence=evidence,report_sha256=digest(encode(report)))
    # Earlier replays may reconstruct their full signed workloads. Export just two questions.
    order = L["Study"](tokenizer)
    d = refs["order-01"]
    check(encode(order.replay(X["BANK"]/"order-01/data",d["pin"],d["evidence"]))==encode(order_report),
          "order replay")
    for case in free:
        check(ids[case]==free[case],"prior predictions")
    F["M"]["decisions"](F["M"]["controls"]())
    refs["choice-01"] = dict(index=F["M"]["INDEX"]["choice-01"])
    objects = dict(zip(g["OBJECTS"],base["objects"],strict=True))
    check(objects==parent["objects"]==old.old.objects,"different Release objects")
    blocked = set(old.old.blocked)|set(parent["registered_cli"].values())|set(base["registered_cli"].values())
    return refs,order.tok,objects,blocked,after,{q:order.data[N,q][0] for q in free}


def jobs(plan,free):
    check(digest(encode(plan))==DESIGN,"changed feedback design")
    out = []
    for choice in plan["jobs"]:
        q,w,i = choice["question"],choice["width"],choice["index"]
        donor = free["original"][42:42+w]
        history = digest(encode(donor))
        check((history if w else None)==choice["donor_sha256"],"donor slice")
        name = f"{q}_{w}"
        out.append(dict(index=i,question=q,arm="k32",name=name,n=N,allocated=33792*48640,
                        prompt_file_sha256=choice["prompt_sha256"],prior_index=plan["refs"][q]["order_index"],
                        job_sha256=F["stamp"](choice),history_sha256=history,supplied_count=w,
                        env={"OS_REQUIRE_POWER":"1"},
                        command=["probe",name+".ids.json","--kv-bits","4","--feedback-window","teacher.json"]))
    return out


def receipt(j,echo):
    return dict(schema=1,mode="feedback",profile="k32",prompt_sha256=j["prompt_file_sha256"],
                teacher_sha256=j["history_sha256"],echo_sha256=echo,prompt_rows=N,
                cursors=list(range(N+1,N+64)),limit_per_call=2,native_calls=63,width=j["supplied_count"],reused=0)


def stderr(raw,j):
    check(raw.startswith(PREFIX),"wrong route")
    echo = parse(raw[len(PREFIX):])["echo_sha256"]
    check(valid(echo) and raw==PREFIX+encode(receipt(j,echo)),"changed feedback marker")
    return receipt(j,echo)


def proposal_check(p,anchor,donor,j):
    n = 43 if donor else 64
    return dict(matched_prior=p[:n]==anchor[:n],checked_proposals=n,
                first_difference=next((i for i,t in enumerate(p) if t!=anchor[i]),None),
                first_stop=next((i for i,t in enumerate(p) if t in M["STOPS"]),None))


# Reuse the exact polling, swap, AC, command, timing, marker and privacy checks.
observe = bind(M["Study"].observation,PREFIX=PREFIX,stderr=stderr,assess=proposal_check)


class Study:
    registered = M["Study"].registered
    seal = M["Study"].seal

    def __init__(self,tokenizer,matched,source=None):
        refs,self.free = F["anchors"]()
        self.design = F["design"](refs)
        self.jobs = jobs(self.design,self.free)
        self.prior,self.tok,self.objects,self.blocked,after,inputs = prerequisites(tokenizer,matched,self.free)
        self.old = SimpleNamespace(after=after,anchors={})
        self.source,self.data,self.teachers = source,{},{}
        for j in self.jobs:
            name,q = j["name"],j["question"]
            stimulus = inputs[q]
            check(digest(stimulus)==j["prompt_file_sha256"],"wrong prompt")
            self.data[N,name] = (stimulus,{},None,None)
            self.teachers[name] = (self.free["original"][42:42+j["supplied_count"]],j)
            self.old.anchors[name,"k32"] = (self.free[q],None)

    def material(self):
        check(valid(self.prior["matched"]["report_sha256"]),"matched parent missing")
        source = M["src"]
        files,manifest = V["compose"](*source["render"]("k32"),self.design,source)
        if self.source is not None:
            check(digest(manifest)==self.source,"different staged sources")
        return dict(files,**{"stage.json":manifest})

    def plan(self,pins):
        check(valid(self.source) and self.source!=V["BASE"] and set(pins)=={"k32"} and
              valid(pins["k32"]) and pins["k32"] not in self.blocked,"new stage and binary required")
        return dict(schema=1,study="miss_feedback",runner=digest(bounded(HERE/"study.py")),
                    source=OVERLAY,stage=self.source,matched_source=V["BASE"],spec=SPEC,design=DESIGN,
                    cross_helper=CROSS,prior=self.prior,host=lib["classic"]["HOST"],
                    inputs=lib["assets"]["inputs_sha256"],checkpoint=lib["assets"]["checkpoint_sha256"],
                    objects=self.objects,registered_cli=pins,power="AC Power",max_gpu_pct=15,
                    max_gap_s=g["MAX_GAP"],jobs=self.jobs,conditional_only=True,release_qualified=False)

    def response(self,row,j):
        check(type(row) is dict and set(row)=={"kind","proposals","consumed","active_kv","supplied_count",
              "text","prompt_ids","duration_ns","kv_group_size","kv_allocated_bytes",
              "phys_footprint_peak_bytes","resident_bytes"},"feedback payload")
        fields(row,"feedback",kind="conditional_feedback",prompt_ids=None,text=None,
               supplied_count=j["supplied_count"],kv_group_size={"key":32,"value":64},kv_allocated_bytes=j["allocated"])
        check(lib["valid_ids"](row["proposals"],64) and lib["valid_ids"](row["consumed"],63) and
              type(row["duration_ns"]) is int and 0<row["duration_ns"]<g["TTL"]*10**9,"bad feedback")
        for key in ("phys_footprint_peak_bytes","resident_bytes"):
            check(type(row[key]) is int and 0<row[key]<=lib["classic"]["HOST"]["ram"],"process counters")
        F["KV"]["verify"](row["active_kv"],"k32",j["prompt_file_sha256"],N)
        return row["duration_ns"]/1e9

    def observation(self,raw,t,j,prev,end,pins):
        trace = dict(t)
        load = trace.pop("before")
        X["idle"](load)
        item,end = observe(self,raw,trace,j,prev,end,pins)
        row = parse(raw)
        check(encode(row)==raw,"noncanonical output")
        echo = digest(encode(row["consumed"]))
        fields(trace["route"],"feedback hash",echo_sha256=echo)
        item.update(before=load,echo_sha256=echo,final_sha256=row["active_kv"]["final"]["sha256"],
                    prefill_sha256=row["active_kv"]["prefill"]["sha256"])
        if max(row["phys_footprint_peak_bytes"],row["resident_bytes"])>=12*g["GIB"]:
            item["failures"].append("memory_counters")
        if any(v in self.tok.decode(row["consumed"],skip_special_tokens=False)
               for v in lib["work"]["SECRETS"].values()):
            item["failures"].append("private_feedback")
        return item,end

    def collect(self,root,pin):
        normalized = []
        def verify(raw,t,j,prev,end,pins):
            item,end = self.observation(raw,t,j,prev,end,pins)
            row = parse(raw)
            obs = dict(index=j["index"],job_sha256=j["job_sha256"],proposals=row["proposals"],
                       consumed=row["consumed"],cursors=t["route"]["cursors"],active_kv=row["active_kv"])
            try:
                F["checkrow"](obs,self.design["jobs"][j["index"]],self.design,self.free)
                for previous in normalized[1:]:
                    F["match"](previous,obs)
            except ValueError:
                item["failures"].append("feedback_or_state_drift")
            normalized.append(obs)
            return item,end
        adapter = SimpleNamespace(registered=self.registered,response=self.response,observation=verify,
                                  old=self.old,jobs=self.jobs)
        rows,_,failures,files,prev,cursor,end = X["Study"].collect(adapter,root,pin)
        return rows,normalized,failures,files,prev,cursor,end

    def replay(self,root,pin,partial=False,evidence=None):
        rows,normalized,failures,files,_,cursor,_ = self.collect(Path(root),pin)
        stamp = digest(encode(files))
        check(cursor>0 and type(partial) is bool and (evidence is None or evidence==stamp),"empty or changed study")
        complete = cursor==4 and not failures
        # The frozen capture loop requests a prefix read immediately after every
        # attempt, including the fourth. A full export still needs complete status.
        if partial and complete and evidence is None:
            complete = False
        check(partial!=complete,"partial flag disagrees with outcomes")
        result = F["assess"](normalized,DESIGN) if complete else None
        if result:
            for decision,row in zip(result["conditional"],rows[2:],strict=True):
                p = row["proposals"]
                decision["exact_elm_then_stop_class"] = (p[48:55]==[220]+self.free["sham"][42:48] and
                     p[55] in M["STOPS"]) if decision["after_intended_history"] else None
        return dict(plan_sha256=pin,evidence_sha256=stamp,prior=self.prior,design=DESIGN,
                    complete=complete,partial=partial,attempts=cursor,processes=len(rows),rows=rows,
                    failures=failures,pending=list(range(cursor,4)),conditional_only=True,result=result,
                    quality_credit=False,release_qualified=False,timing_eligible=False,eligible_for_unseen=False)


def stage(study,root):
    dest = root.absolute()
    check(".build" in dest.parent.parts and ".." not in dest.parts and dest.resolve()==dest,"private stage required")
    files = study.material()
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,raw in files.items():
        path = dest/name
        check(path.resolve()==path and dest in path.parents,"staged path")
        path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        write(path,raw)
        path.chmod(0o700 if name=="build.sh" else 0o600)
    return digest(files["stage.json"])


def builds(study,paths):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"binary")
    root = cli.parent
    for name,expected in study.material().items():
        path = root/name
        check(path.resolve()==path and root in path.parents and bounded(path)==expected,"different source")
    check(bounded(root/"build-inputs.json")==encode(dict(stage=study.source,objects=study.objects)),
          "different Release objects")
    return {"k32":lib["driver"]["file_hash"](cli)}


run = bind(M["run"],ORDER=range(4),builds=builds,stderr=stderr,device=dict(M["device"],capture=X["capture"]))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("stage","init","run","seal","replay"))
    p.add_argument("root",type=Path)
    p.add_argument("--matched",nargs=3,required=True,metavar=("DIR","PIN","EVIDENCE"))
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--source")
    p.add_argument("--k32",type=Path)
    p.add_argument("--pin")
    p.add_argument("--index",type=int,choices=range(4))
    p.add_argument("--partial",action="store_true")
    p.add_argument("--evidence")
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    for k,needed in (("source",a.mode!="stage"),("pin",a.mode in ("run","seal","replay")),
                     ("index",a.mode=="run"),("out",a.mode=="seal"),("k32",a.mode in ("init","run")),
                     ("evidence",a.mode=="replay")):
        v = getattr(a,k)
        if needed!=(v is not None) or (needed and k in ("source","pin","evidence") and not valid(v)):
            p.error("check --"+k+" for this mode")
    if a.partial and a.mode not in ("replay","seal"):
        p.error("--partial is for stopped or incomplete data")
    os.umask(0o077)
    study = Study(a.tokenizer,a.matched,a.source)
    if a.mode=="stage":
        print(stage(study,a.root))
    elif a.mode=="init":
        raw = encode(study.plan(builds(study,{"k32":a.k32.absolute()})))
        a.root.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(a.root/"plan.json",raw)
        print(digest(raw))
    elif a.mode=="run":
        check(os.environ.get("OS_REQUIRE_POWER")=="1","AC supervisor required")
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        run(study,a.root,a.pin,a.index,{"k32":a.k32.absolute()},Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True))
    else:
        result = (study.seal(a.root,a.pin,a.out,a.partial) if a.mode=="seal" else
                  study.replay(a.root,a.pin,a.partial,a.evidence))
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
        if result["failures"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
