"""Single-use prefill value contrast. Only the explicit run action launches a process."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal

HERE = Path(__file__).resolve().parent
REVIEW = "6333001b47d77abbce6817b9570f49168f4a16405382ee92da16f31e78ea49c7"
STAGER = "3ec96ed5a2590fd46b4f452334abaf6fab51ae6947d2953cd026bedbd4fb5faa"
STAGE = "a6104b60ae4f84afde186b0f9a2ef644585954b2e5f4c313ac00f36bd2ec9ef9"
for name,h in (("stage.py",STAGER),("review.py",REVIEW)):
    src = HERE/name
    if src.resolve()!=src or sha256(src.read_bytes()).hexdigest()!=h:
        raise ValueError("unexpected trial source")
V = runpy.run_path(str(HERE/"review.py"))
S,H,O,R,N,read,parse,check,encode,digest,bind,SCHEDULE,MODES = (V[k] for k in
    ("S","H","O","R","N","read","parse","check","encode","digest","bind","SCHEDULE","MODES"))
g,write = H["g"],H["write"]
inputs = bind(H["E"]["inputs"],V={"STAGE":STAGE})
control = bind(H["Study"].describe,SCHEDULE=SCHEDULE)
summarize = bind(H["Study"].replay,SCHEDULE=SCHEDULE,STAGE=STAGE)
plan_for = bind(H["Study"].plan,SCHEDULE=SCHEDULE,CASES={"sham":42})


def proof(paths,old):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"binary")
    stage = parse(read(cli.parent/"stage.json",STAGE))
    check(stage["profile"]=="earlier-value" and stage["split_parent"]==S["STAGE"]
          and stage["generator"]["ProjectEarlierValue/stage.py"]==STAGER
          and stage["prompts"]=={"32704/sham":V["PROMPT"]} and stage["modes"]==list(MODES)
          and stage["kv_group_size"]==O["WIDTH"]["k32"],"stage scope")
    for path,pin in stage["output"].items():
        O["stage"]["read"](cli.parent/path,pin)
    check(read(cli.parent/"build-inputs.json")==inputs(old["objects"]),"release objects")
    return {"k32":digest(cli.read_bytes())}


class Study(H["Study"]):
    def __init__(self,tokenizer,parent):
        p,self.after,self.forbidden = V["parent"](tokenizer,parent)
        self.lib,self.tok,self.old,self.order_plan = p.lib,p.tok,p.old,p.order_plan
        self.orders,self.codes = p.orders,p.codes
        ids,positions = O["prior"]["prompt"](self.tok,N,O["SEED"],document="logbook",
                                            records=(p.codes["sham"],p.orders["sham"]))
        raw = encode(ids)[:-1]
        check(digest(raw)==V["PROMPT"] and positions==[1001,5243,9809,14050,18617,22858,27424,31665],
              "changed sham")
        self.data = {(N,"sham"):(raw,None,None,None)}
        self.controls_setup()

    def controls_setup(self):
        self.baseline,self.active = V["anchors"]()
        self.target = V["expected"](self.codes["sham"],self.orders["sham"])
        prior = self.grade("sham",self.baseline)
        check((prior["correct_positions"],prior["visible_ids"],prior["stop"],prior["exact"])==(6,48,151645,False)
              and prior["slots"]["Birch"]["source"]=="Elm" and prior["slots"]["Elm"]["observed"]=="absent",
              "original failure")

    def plan(self,binaries):
        p = plan_for(self,binaries)
        check(binaries["k32"] not in self.forbidden,"requires a separately scoped executable")
        return dict(p,study="earlier-value",runner=digest(read(HERE/"study.py")),review=REVIEW,
                    study_base=V["BASE"],stage=STAGE,stager=STAGER,split_parent=S["STAGE"],
                    parent_pin=V["PIN"],parent_evidence=V["EVIDENCE"],choice_index=V["K"]["CHOICE"],
                    prior_joint_failure=True,order_pin=p["parent_pin"],order_evidence=p["parent_evidence"],
                    build_inputs=digest(inputs(self.old["objects"])),
                    budgets={m:R["budget"]("bf16" if m=="value" else m) for m in MODES},
                    criterion="preserve first 42 IDs, both final fields in place, exact stop 151645 at 55")

    def describe(self,job,row,proc):
        i,name,mode = job["index"],job["name"],job["mode"]
        check((name,mode)==SCHEDULE[i],"wrong mode")
        if i<2:
            out = control(self,job,row,proc)
            if not R["same"](row["active_kv"],self.active):
                out["failures"].append("choice_active_drift")
            return out
        ref,rounded = self.controls["reference"],self.controls["rounded"]
        ids = row["token_ids"]
        state = V["verify"](row,name,mode)
        answer = self.grade(name,ids)
        check(answer["predictions_sha256"]==state["predictions_sha256"] and answer["stop"]==state["stop_id"]
              and state["last_callback_ns"]<=proc["elapsed_s"]*1e9,"callback origin")
        comp = R["compare"](ref,row,candidate=True)
        # Same-length final slices contain their own verified prefill prefix.
        def changed(phase):
            a,b = (r["active_kv"][phase]["planes"] for r in (ref,row))
            return {j for j,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y}
        comp["prefix_contrast_retained"] = changed("prefill")<=changed("final")
        holds = list(comp["state_holds"])
        comp["first_seam_contrast"] = R["seam_match"](rounded,row)
        if not comp["first_seam_contrast"]:
            holds.append("seam_mismatch")
        if not proc["sampled_below_12_gib"]:
            holds.append("memory")
        if max(state["mlx_peak_bytes"],row["phys_footprint_peak_bytes"],row["resident_bytes"])>=R["LIMIT"]:
            holds.append("high_water")
        q = R["quality"](name,self.grade(name,self.baseline),answer,ids)
        out = dict(**answer,mode=mode,token_ids=ids,state=state,comparison=comp,quality=q,failures=holds,
                   differences_vs_anchor=[k for k,x in enumerate(ids) if x!=self.baseline[k]],
                   callback_ns=row["callback_ns"],peak_bytes=proc["sampled_peak_bytes"],
                   phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],resident_bytes=row["resident_bytes"],
                   samples=proc["samples"],exit_misses=proc["possible_exit_polls"],power=proc["power"],
                   before=proc["before"],swapouts=proc["swapouts"],elapsed_s=proc["elapsed_s"],
                   ttft_s=row["ttft_s"],first_text_s=row["first_text_s"])
        return V["decision"](out,self.target)

    def replay(self,root,pin,evidence=None,partial=False):
        x = summarize(self,root,pin,evidence,partial)
        decision = dict(status="unverified" if x["failures"] else "pending")
        if len(x["cases"])==3:
            decision = x["cases"][-1].get("decision",decision)
        check((decision["status"]=="recovered_both")==x["complete"],"decision mismatch")
        return dict(x,decision=decision,documents_planned=1,questions_planned=1,prior_joint_failure=True,
                    parent_pin=V["PIN"],parent_evidence=V["EVIDENCE"],choice_index=V["K"]["CHOICE"],
                    order_pin=x["parent_pin"],order_evidence=x["parent_evidence"])


def replay(folder,pin,stamp,tokenizer,parent,stopped):
    """Catalog entry point. Rebuild from data directories, never from a previous verdict."""
    check(R["stamp"](pin) and R["stamp"](stamp),"external digests required")
    doc = Study(tokenizer,parent).replay(Path(folder),pin,stamp)
    check(stopped is bool(doc["failures"]),"terminal flag drift")
    return doc


def run(study,root,pin,index,paths,model):
    check("OS_LAYER_HISTORY" not in os.environ and os.getenv("OS_REQUIRE_POWER")=="1","selector or AC guard")
    capture = bind(H["capture"],SCHEDULE=SCHEDULE)
    runner = bind(O["run"],SCHEDULE=SCHEDULE,proof=proof,g=dict(g,capture=capture),FAILURES=H["CODES"])
    return runner(study,root,pin,index,paths,model)


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    for name in ("stage","init","run","replay","seal"):
        cmd = sub.add_parser(name)
        cmd.add_argument("folder",type=Path)
        cmd.add_argument("--value",nargs=3,required=True,metavar=("DATA","PIN","EVIDENCE"))
        if name!="run":
            cmd.add_argument("--tokenizer",type=Path,required=True)
        if name=="stage":
            cmd.add_argument("--source",type=Path,required=True)
            cmd.add_argument("--check",action="store_true")
        if name not in ("stage","init"):
            cmd.add_argument("--pin",required=True)
        if name in ("init","run"):
            cmd.add_argument("--cli",type=Path,required=True)
        if name=="run":
            cmd.add_argument("--index",type=int,choices=range(3),required=True)
        if name=="replay":
            group = cmd.add_mutually_exclusive_group(required=True)
            group.add_argument("--evidence")
            group.add_argument("--partial",action="store_true")
        if name=="seal":
            cmd.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    os.umask(0o077)
    if a.action=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        a.tokenizer = model/"tokenizer.json"
    study = Study(a.tokenizer,a.value)
    if a.action=="stage":
        stage = O["trusted"](HERE/"stage.py",STAGER)["stage"]
        check(stage(a.source)==STAGE and stage(a.source,a.folder,a.check)==STAGE,"stage receipt")
        print(STAGE)
        return
    if a.action in ("init","run"):
        paths = {"k32":a.cli.absolute()}
    if a.action=="init":
        raw = encode(study.plan(proof(paths,study.old)))
        a.folder.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(a.folder/"plan.json",raw)
        print(digest(raw))
        return
    if a.action=="run":
        r = run(study,a.folder,a.pin,a.index,paths,model)
        print(json.dumps({k:r[k] for k in ("failures","pending","decision")}))
    else:
        if a.action=="seal":
            r = study.seal(a.folder,a.pin,a.out)
        else:
            r = study.replay(a.folder,a.pin,a.evidence,a.partial)
        print(json.dumps(r,sort_keys=True,allow_nan=False,indent=2))
    if r["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Earlier-value rejected. Verify the parent evidence, controls, inputs and resource guards.") from None
