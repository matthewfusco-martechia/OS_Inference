"""Fresh K32 coefficient screen. 'run' can start exactly one supervised index."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json
import os
import runpy
import signal
import subprocess

HERE = Path(__file__).resolve().parent
REVIEW = "a3d0cdc393d11519a7b8a3c3ccdb6115f041d6b06ad8015f0f8225abfd3856b7"
STAGER = "d77c94d42da4e71c1c67bed565bdc7524c681ca87f0b3c645a74d4396f6db466"
SWIFT = "58cde6026b2434cba52ba15c907178eefbc1328b1531c0acd1232a1165ec2e2b"
STAGE = "fb5360e03e0f38f6523e64d2d6497bc979ffc0db5ecc66a757efd1f865a7a2b8"
for p,h in ((HERE/"review.py",REVIEW),(HERE.parent/"ProjectFitRead/stage.py",STAGER),
            (HERE.parent/"ProjectFitRead/Fit.swift.in",SWIFT)):
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=h:
        raise ValueError("changed study source")
A = runpy.run_path(str(HERE/"review.py"))
L,R,E,O,V,g,N,C,P,SCHEDULE,MODES,CASES = (A[k] for k in
    ("L","R","E","O","V","g","N","C","P","SCHEDULE","MODES","CASES"))
check,read,digest,encode,parse,write,bind = (L[x] for x in
    ("check","read","digest","encode","parse","write","bind"))
inputs = bind(E["inputs"],V={"STAGE":STAGE})
CODES = {**L["CODES"],"fit receipt or order":"marker","coefficient histogram":"histogram",
         "reported peak":"scratch","fit operand witness":"witness","missing fit proof":"missing_proof",
         "operand drift":"operand","K32 route":"route","scorer disagreement":"scorer"}
scan = bind(O["Study"].collect,FAILURES=CODES)


def proof(paths,old):
    cli = paths["k32"]
    check(set(paths)=={"k32"} and cli.name=="oscilla" and cli.resolve()==cli
          and cli.is_file() and os.access(cli,os.X_OK),"binary")
    m = parse(read(cli.parent/"stage.json",STAGE))
    C["C"]["expect"](m,profile="fit-read",k32_parent=L["BASE"],kv_group_size=C["ROUTE"]["kv_group_size"],
        modes=list(MODES),witness_bytes=32768,audit_format="oscilla-kv-v1",operand_stage=P["STAGE"],
        prompts={"32704/"+k:h for k,h in R["PROMPTS"].items()})
    for k,h in (("stage.py",STAGER),("Fit.swift.in",SWIFT)):
        check(m["generator"]["ProjectFitRead/"+k]==h,"wrong stage inputs")
        read(HERE.parent/"ProjectFitRead"/k,h)
    for k,h in m["output"].items():
        O["stage"]["read"](cli.parent/k,h)
    check(read(cli.parent/"build-inputs.json")==inputs(old["objects"]),"wrong build inputs")
    return {"k32":digest(cli.read_bytes())}


class Study(L["Study"]):
    def __init__(self,tokenizer,operand):
        self.link(operand)
        super().__init__(tokenizer)
        # Preserve the exact already-scored job 06 input under the criterion's shorter name.
        self.codes["dictionary"] = self.codes.pop(R["D"])
        self.orders["dictionary"] = self.orders.pop(R["D"])
        self.data[N,"dictionary"] = self.data.pop((N,R["D"]))
        self.confirm()

    def link(self,operand):
        self.parent = tuple(operand)
        self.proof = A["operand"](self.parent)
        self.anchors,self.public = A["history"]()

    def confirm(self):
        check(set(self.data)=={(N,k) for k in CASES},"outside study")
        for k in CASES:
            a = self.anchors[k]
            check(digest(self.data[N,k][0])==a["prompt"] and
                  list(a["gold"].values())==[self.codes[k][j] for j in self.orders[k]] and
                  R["same"](a["grade"],A["original"](self.grade(k,a["ids"]))),"original answers")

    def attest(self):
        check(R["same"](A["operand"](self.parent),self.proof),"operand drift")

    def plan(self,binaries):
        self.attest()
        check(R["stamp"](STAGE) and set(binaries)=={"k32"} and R["stamp"](binaries["k32"]) and
              binaries["k32"]!=self.proof["binary"] and
              all(binaries["k32"] not in x["registered_cli"].values() for x in (self.old,self.order_plan)),
              "new executable")
        self.binary = binaries["k32"]
        jobs = [dict(index=i,name=name,mode=mode,n=N,group="k32",order=list(self.orders[name]),
                     command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                     prompt_file_sha256=a["prompt"],allocated=C["ROUTE"]["kv_allocated_bytes"],
                     anchor_sha256=O["stamp"](a["ids"]),control_roots=a["state"])
                for i,(name,mode) in enumerate(SCHEDULE) for a in [self.anchors[name]]]
        return dict(schema=1,study="fit-trial",runner=digest(read(HERE/"study.py")),review=REVIEW,
                    criteria=A["CRITERIA"],fit=A["FIT"],layer=A["LAYER"],operand_review=A["OPERAND"],
                    operand=self.proof,stage=STAGE,stager=STAGER,swift=SWIFT,k32_stage=L["BASE"],
                    public=self.public,parent_pin=E["PIN"],parent_evidence=E["EVIDENCE"],
                    k32_pin=O["OLD"],k32_evidence=O["EVIDENCE"],clock=R["CLOCK"],
                    registered_cli=binaries,inputs=self.old["inputs"],host=self.old["host"],
                    checkpoint=self.old["checkpoint"],objects=self.old["objects"],
                    build_inputs=digest(inputs(self.old["objects"])),jobs=jobs,
                    max_gap_s=g["MAX_GAP"],timeout_s=g["TTL"],max_gpu_pct=15,cap_exclusive=A["LIMIT"],
                    budget=C["budget"](),witness_bytes=32768,metal_limits=[A["MIN_METAL"],A["MAX_METAL"]],
                    required_prefix=dict(sham=42,original=48,dictionary=56,exchange=56),
                    required_stop_index=55,required_exact=True,control_64_ids_and_all_planes=True,
                    halt_on_first_failure=True,assisted=False,supplied_history=False,
                    timing_eligible=False,eligible_for_unseen=False,release_qualified=False)

    def response(self,row,job):
        check(A["EXTRA"]<=row.keys(),"missing fit proof")
        return O["Study"].response(self,{k:v for k,v in row.items() if k not in A["EXTRA"]},job)

    def validate(self,raw,trace,job,binary,previous,end):
        row,proc,ended = super().validate(raw,trace,job,binary,previous,end)
        marks = [0]+[s["seconds"] for s in trace["samples"]]+trace["missed"]+[proc["elapsed_s"]]
        proc["max_gap_ns"] = round(1e9*max(b-a for a,b in zip(marks,marks[1:])))
        check(0<proc["max_gap_ns"]<=1_500_000_000,"unobserved memory interval")
        return row,proc,ended

    def collect(self,root,pin):
        self.controls,self.normalized = {},[]
        return scan(self,root,pin)

    def describe(self,job,row,proc):
        i,name,mode = job["index"],job["name"],job["mode"]
        check(i==len(self.normalized) and (name,mode)==SCHEDULE[i],"sequence")
        anchor,ids = self.anchors[name],row["token_ids"]
        answer = self.grade(name,ids)
        state = A["verify"](row,name,mode,self.proof["prefill_order"],anchor)
        check(answer["predictions_sha256"]==state["predictions_sha256"] and answer["stop"]==state["stop_id"]
              and state["last_callback_ns"]<=proc["elapsed_s"]*1e9,"callback origin")
        failures = []
        out = dict(**answer,mode=mode,token_ids=ids,state=state,failures=failures,callback_ns=row["callback_ns"],
            peak_bytes=proc["sampled_peak_bytes"],resident_bytes=row["resident_bytes"],
            phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],samples=proc["samples"],
            exit_misses=proc["possible_exit_polls"],max_gap_ns=proc["max_gap_ns"],
            power=proc["power"],before=proc["before"],swapouts=proc["swapouts"],elapsed_s=proc["elapsed_s"],
            ttft_s=row["ttft_s"],first_text_s=row["first_text_s"],forced_completion_s=state["last_callback_ns"]/1e9,
            prior_stop_index=anchor["grade"]["visible_ids"])
        first = state["first_difference"]
        out["first_difference_through_stop"] = (first if first is not None and
            first<=min(out["prior_stop_index"],answer["visible_ids"]) else None)
        if not proc["sampled_below_12_gib"]:
            failures.append("memory")
        if max(state["mlx_peak_bytes"],row["phys_footprint_peak_bytes"],row["resident_bytes"])>=A["LIMIT"]:
            failures.append("high_water")
        if mode!="fit":
            if ids!=anchor["ids"]:
                failures.append("control_id_drift")
            if anchor["state"] is not None and [state[k] for k in C["J"]["ROOTS"]]!=anchor["state"]:
                failures.append("historical_state_drift")
        if mode=="off":
            self.controls = {"off":dict(row,prompt_ids=None,text=None)}
        else:
            comp = A["compare"](self.controls["off"],row,mode)
            out["comparison"] = comp
            failures.extend(comp["state_holds"])
        if mode=="fit":
            out["quality"] = A["quality"](name,answer,anchor,ids)
        if not failures:
            audit = A["normalize"](job,self.binary,row,proc,state,answer,self.proof)
            off = audit if mode=="off" else self.normalized[i-i%3]
            shadow = self.normalized[i-1] if mode=="fit" else None
            try:
                C["validate"](audit,anchor,name,mode,off,shadow)
            except ValueError as exc:
                if mode=="fit" and str(exc) in A["NEGATIVES"]:
                    out["phase"] = "scored_negative"
                    failures.append(A["NEGATIVES"][str(exc)])
                else:
                    out["phase"] = "implementation_failure"
                    failures.append("criterion_mismatch")
        else:
            out["phase"] = "resource_hold" if failures[0] in ("memory","high_water") else "implementation_failure"
            audit = dict(index=i,binary=self.binary,failures=failures)
        self.normalized.append(audit)
        return out

    def replay(self,root,pin,evidence=None,partial=False):
        _,rows,files,_,_ = self.collect(root,pin)
        stamp = digest(encode(files))
        check(evidence is None or stamp==evidence,"evidence drift")
        failures = []
        for row in rows:
            i = row["index"]
            row.setdefault("mode",SCHEDULE[i][1])
            if row["failures"]:
                failures.append(dict(index=i,name=row["name"],mode=row["mode"],codes=row["failures"],
                                      phase=row.get("phase","interrupted")))
        full = len(rows)==len(SCHEDULE) and not failures
        check(rows and (partial or full or failures),"unfinished")
        if len(rows)!=len(self.normalized):
            check(failures and len(rows)==len(self.normalized)+1,"incomplete verification")
            self.normalized.append(dict(index=len(rows)-1,binary=self.binary,failures=rows[-1]["failures"]))
        gate = C["_gate"](self.normalized,self.anchors)
        check((gate["status"]=="failed")==bool(failures) and (gate["status"]=="complete")==full,"decision drift")
        first = failures[0] if failures else None
        verdict = ("complete" if full else "pending" if not first else "scored_negative"
                   if first["phase"]=="scored_negative" else "resource_hold"
                   if set(first["codes"])&RESOURCE else "implementation_failure")
        triplets = []
        for start in range(0,len(rows),3):
            batch = rows[start:start+3]
            triplets.append(dict(name=batch[0]["name"],indices=[x["index"] for x in batch],
                accepted=len(batch)==3 and not batch[-1]["failures"],
                controls_match=len(batch)>=2 and not any(x["failures"] for x in batch[:2]),
                quality=batch[-1].get("quality")))
        return dict(plan_sha256=pin,evidence_sha256=stamp,stage=STAGE,complete=full,verdict=verdict,
                    operand=self.proof,parent_pin=E["PIN"],parent_evidence=E["EVIDENCE"],
                    k32_pin=O["OLD"],k32_evidence=O["EVIDENCE"],strict_gate=gate,first_failure=first,
                    failures=failures,cases=rows,triplets=triplets,pending=list(range(len(rows),len(SCHEDULE))),
                    documents_planned=2,questions_planned=4,assisted=False,supplied_history=False,
                    timing_eligible=False,eligible_for_unseen=False,release_qualified=False,
                    original_gate_unchanged=True,clock="instrumented runTurn callbacks, ns, 64-ID audit")


RESOURCE = {"memory","high_water","resource","power","clock_power","swap","preflight","resident",
            "load","poll_gap","poll_miss","poll_exit","sample"}


def capture(study,cli,model,job,binary,previous,temp):
    """Keep the original collector, samples and environment allowlist with two explicit selectors."""
    study.attest()
    def spawn(command,*,env,**kwargs):
        check(env.pop("OS_LAYER_HISTORY")==job["mode"] and not {"OS_FIT_MODE","OS_FIT_PREFILL"}&env.keys(),
              "selector")
        return subprocess.Popen(command,env=dict(env,OS_FIT_MODE=job["mode"],
                                OS_FIT_PREFILL=study.proof["prefill_order"]),**kwargs)
    proxy = SimpleNamespace(Popen=spawn,DEVNULL=subprocess.DEVNULL,
                            SubprocessError=subprocess.SubprocessError,TimeoutExpired=subprocess.TimeoutExpired)
    return bind(L["capture"],subprocess=proxy,SCHEDULE=SCHEDULE,R=dict(R,PROMPTS=A["PROMPTS"]))(
        study,cli,model,job,binary,previous,temp)


run = bind(O["run"],proof=proof,SCHEDULE=SCHEDULE,g=dict(g,capture=capture),FAILURES=CODES)


def main():
    parser = ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action",required=True)
    for mode in ("init","run","replay","seal"):
        p = subs.add_parser(mode)
        p.add_argument("folder",type=Path)
        p.add_argument("--operand",nargs=3,required=True,metavar=("DATA","PIN","EVIDENCE"))
        if mode!="init":
            p.add_argument("--pin",required=True)
        if mode=="run":
            p.add_argument("--index",required=True,type=int,choices=range(len(SCHEDULE)))
        else:
            p.add_argument("--tokenizer",type=Path,required=True)
        if mode in ("init","run"):
            p.add_argument("--cli",type=Path,required=True)
        if mode=="replay":
            p.add_argument("--evidence")
            p.add_argument("--partial",action="store_true")
        if mode=="seal":
            p.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    os.umask(0o077)
    dep = Path(args.operand[0]).resolve()
    for folder in (args.folder,getattr(args,"out",args.folder)):
        check(dep!=folder.resolve() and dep not in folder.resolve().parents,"separate parent data")
    if args.action=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        args.tokenizer = model/"tokenizer.json"
    study = Study(args.tokenizer,args.operand)
    if args.action in ("init","run"):
        paths = {"k32":args.cli.absolute()}
    if args.action=="init":
        plan = encode(study.plan(proof(paths,study.old)))
        args.folder.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(args.folder/"plan.json",plan)
        print(digest(plan))
        return
    if args.action=="run":
        report = run(study,args.folder,args.pin,args.index,paths,model)
        print(json.dumps(dict(index=args.index,verdict=report["verdict"],first_failure=report["first_failure"])))
    elif args.action=="seal":
        report = study.seal(args.folder,args.pin,args.out)
    else:
        check(args.partial or args.evidence,"supply sealed evidence")
        report = study.replay(args.folder,args.pin,args.evidence,args.partial)
    if args.action!="run":
        print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
    if report["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Fit trial rejected. Check the operand proof, plan, receipts and source pins.") from None
