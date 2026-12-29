"""Preregister both dictionary sentinels. Only run launches one queued job."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal

HERE = Path(__file__).resolve().parent
REVIEW = "76687cb09948b1bb063fb63ef71027536ee3122332efe49d900bc588a62c99dc"
STAGER = "80e50fab2e88bcd95451a552d3bf59b4c6039c5aed04f190d02ad6e5e5146181"
STAGE = "bf491b5b06f858fac4635b3d5876304b9939817d9e170b61b1fe6ea51a443919"
for name,h in (("stage.py",STAGER),("review.py",REVIEW)):
    path = HERE/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=h:
        raise ValueError("unexpected split source")
V = runpy.run_path(str(HERE/"review.py"))
H,R,O,N,D,read,parse,check,encode,digest,bind,SIDES = (V[k] for k in
    ("H","R","O","N","D","read","parse","check","encode","digest","bind","SIDES"))
write,g = H["write"],H["g"]
inputs = bind(H["E"]["inputs"],V={"STAGE":STAGE})


def proof(paths,old):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"binary")
    record = parse(read(cli.parent/"stage.json",STAGE))
    check(record["profile"]=="history-split" and record["layer_parent"]==H["STAGE"] and
          record["generator"]["ProjectHistorySplit/stage.py"]==STAGER and
          record["prompts"]=={"32704/"+D:R["PROMPTS"][D]} and
          record["modes"]==["reference","rounded",*SIDES] and
          record["kv_group_size"]==O["WIDTH"]["k32"],"split source")
    for name,pin in record["output"].items():
        O["stage"]["read"](cli.parent/name,pin)
    check(read(cli.parent/"build-inputs.json")==inputs(old["objects"]),"release objects")
    return {"k32":digest(cli.read_bytes())}


class Study(H["Study"]):
    def __init__(self,tokenizer,parent,side):
        prior = H["Study"](tokenizer)
        self.authority = V["parent"](prior,parent)
        self.after = self.authority["end"]
        self.lib,self.tok,self.old,self.order_plan = prior.lib,prior.tok,prior.old,prior.order_plan
        self.codes,self.orders = prior.codes,prior.orders
        self.data = {(N,D):prior.data[N,D]}
        self.configure(side)

    def configure(self,side):
        check(side in SIDES,"unknown contrast")
        self.side = side
        self.schedule = [(D,m) for m in ("reference","rounded",side)]

    def plans(self,binaries):
        template = super().plan(binaries)
        check(binaries["k32"]!=self.authority["binary"],"requires new binary")
        plans = {}
        for side in SIDES:
            jobs = [dict(j,mode=m) for j,m in zip(template["jobs"][:3],("reference","rounded",side),strict=True)]
            check(all(j["name"]==D and j["prompt_file_sha256"]==R["PROMPTS"][D] for j in jobs),"scope")
            plans[side] = dict(template,study="history-split",side=side,registered_sides=list(SIDES),
                runner=digest(read(HERE/"study.py")),review=REVIEW,stager=STAGER,stage=STAGE,
                study_base=V["BASE"],layer_parent=H["STAGE"],parent_pin=V["PIN"],parent_evidence=V["EVIDENCE"],
                order_pin=template["parent_pin"],order_evidence=template["parent_evidence"],
                jobs=jobs,build_inputs=digest(inputs(self.old["objects"])),protected_prefix={D:56},
                budgets={j["mode"]:R["budget"]("bf16" if j["mode"]==side else j["mode"]) for j in jobs},
                prior_joint_failure=True,criterion="keep all eight fields and the 56 IDs through the first stop")
        return plans

    def plan(self,binaries):
        return self.plans(binaries)[self.side]

    def describe(self,job,row,proc):
        i,mode,ids = job["index"],job["mode"],row["token_ids"]
        check((job["name"],mode)==self.schedule[i],"wrong mode")
        prior = self.authority["rows"]
        if i<2:
            out = super().describe(job,row,proc)
            for hold in V["control_holds"](row,prior[i]):
                if hold not in out["failures"]:
                    out["failures"].append(hold)
            return out
        ref,rounded = self.controls["reference"],self.controls["rounded"]
        state = V["verify"](row,D,mode)
        answer = self.grade(D,ids)
        check(answer["predictions_sha256"]==state["predictions_sha256"] and answer["stop"]==state["stop_id"]
              and state["last_callback_ns"]<=proc["elapsed_s"]*1e9,"callback origin")
        comp = R["compare"](ref,row,candidate=True)
        holds = list(comp["state_holds"])
        comp["first_seam_contrast"] = V["seam_ok"](rounded,row,prior[2],mode)
        if not comp["first_seam_contrast"]:
            holds.append("seam_mismatch")
        if not proc["sampled_below_12_gib"]:
            holds.append("memory")
        if max(state["mlx_peak_bytes"],row["phys_footprint_peak_bytes"],row["resident_bytes"])>=R["LIMIT"]:
            holds.append("high_water")
        quality = R["quality"](D,self.grade(D,ref["token_ids"]),answer,ids)
        decision = (dict(status="unverified",holds=holds) if holds else
                    V["contrast"](ids,prior[2]["token_ids"],answer,quality))
        return dict(**answer,mode=mode,token_ids=ids,state=state,comparison=comp,quality=quality,
                    decision=decision,failures=holds+quality["quality_holds"],
                    differences_vs_anchor=[k for k,x in enumerate(ids) if x!=ref["token_ids"][k]],
                    callback_ns=row["callback_ns"],peak_bytes=proc["sampled_peak_bytes"],
                    phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],resident_bytes=row["resident_bytes"],
                    samples=proc["samples"],exit_misses=proc["possible_exit_polls"],power=proc["power"],
                    before=proc["before"],swapouts=proc["swapouts"],elapsed_s=proc["elapsed_s"],
                    ttft_s=row["ttft_s"],first_text_s=row["first_text_s"])

    def replay(self,root,pin,evidence=None,partial=False):
        summarize = bind(H["Study"].replay,SCHEDULE=self.schedule,STAGE=STAGE)
        result = summarize(self,root,pin,evidence,partial)
        signatures = pins(self.plans(parse(read(root/"plan.json",pin))["registered_cli"]))
        check(signatures[self.side]==pin,"plan identity")
        decision = dict(status="unverified" if result["failures"] else "pending")
        if len(result["cases"])==3:
            decision = result["cases"][2].get("decision",decision)
        check((decision["status"]=="exact_retention")==result["complete"],"retention mismatch")
        return dict(result,side=self.side,pair_pins=signatures,questions_planned=1,documents_planned=1,
                    parent_pin=V["PIN"],parent_evidence=V["EVIDENCE"],prior_joint_failure=True,
                    decision=decision,order_pin=result["parent_pin"],order_evidence=result["parent_evidence"])


def pins(plans):
    return {k:digest(encode(plans[k])) for k in SIDES}


def register(root,plans):
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    for side in SIDES:
        (root/side).mkdir(mode=0o700)
        write(root/side/"plan.json",encode(plans[side]))
    return pins(plans)


def both_registered(study,root,pin):
    check(root.name==study.side and root.resolve()==root.absolute(),"registration folder")
    pair = study.plans(parse(read(root/"plan.json",pin))["registered_cli"])
    for side,h in pins(pair).items():
        read(root.parent/side/"plan.json",h)


def run(study,root,pin,index,paths,model):
    both_registered(study,root,pin)
    check("OS_LAYER_HISTORY" not in os.environ,"caller selector")
    capture = bind(H["capture"],SCHEDULE=study.schedule)
    runner = bind(O["run"],SCHEDULE=study.schedule,proof=proof,g=dict(g,capture=capture),FAILURES=H["CODES"])
    return runner(study,root,pin,index,paths,model)


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    for name in ("init","run","replay","seal","compare"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--parent",nargs=3,required=True,metavar=("DATA","PIN","EVIDENCE"))
        if name!="run":
            cmd.add_argument("--tokenizer",type=Path,required=True)
        if name=="compare":
            for side in SIDES:
                cmd.add_argument("--"+side,nargs=3,required=True,metavar=("DATA","PIN","EVIDENCE"))
            continue
        cmd.add_argument("folder",type=Path)
        if name!="init":
            cmd.add_argument("--side",choices=SIDES,required=True)
            cmd.add_argument("--pin",required=True)
        if name in ("init","run"):
            cmd.add_argument("--cli",type=Path,required=True)
        if name=="run":
            cmd.add_argument("--index",type=int,choices=range(3),required=True)
        if name=="replay":
            x = cmd.add_mutually_exclusive_group(required=True)
            x.add_argument("--evidence")
            x.add_argument("--partial",action="store_true")
        if name=="seal":
            cmd.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    os.umask(0o077)
    if args.action=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        args.tokenizer = model/"tokenizer.json"
    if args.action=="compare":
        reports = {}
        for side in SIDES:
            data,pin,stamp = getattr(args,side)
            reports[side] = Study(args.tokenizer,args.parent,side).replay(Path(data),pin,stamp)
        print(json.dumps(V["paired"](**reports),allow_nan=False,sort_keys=True,indent=2))
        return
    study = Study(args.tokenizer,args.parent,getattr(args,"side","key"))
    if args.action in ("init","run"):
        paths = {"k32":args.cli.absolute()}
    if args.action=="init":
        print(json.dumps(register(args.folder,study.plans(proof(paths,study.old))),sort_keys=True))
        return
    if args.action=="run":
        result = run(study,args.folder,args.pin,args.index,paths,model)
        print(json.dumps({k:result[k] for k in ("side","failures","decision","pending")}))
    else:
        if args.action=="seal":
            result = study.seal(args.folder,args.pin,args.out)
        else:
            result = study.replay(args.folder,args.pin,args.evidence,args.partial)
        print(json.dumps(result,allow_nan=False,sort_keys=True,indent=2))
    if result["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("History split rejected. Check the parent, source, registration and records.") from None
