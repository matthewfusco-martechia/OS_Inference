"""Conditioned on two sealed sham negatives. Only 'run' can launch anything."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
VALUES = "7864ce8698a75e2dcde2a146bbf940f25ce2b2698f35421a4c1dc77d79a404a5"
STAGER = "49d62772ee2f38c08495ecc124afb831f0ee393505558387dc152eb93c236761"
CARRY = "3139c57842e3f4e6f78369396e8026be7557147eff99f488fee3b59d750ad51f"
STAGE = "29153246a3ed16c1ee862deb0350580e170fa0dec35b134d3b454257f9196618"
REVIEW = "bfd1bb6790b425ee72f46cc75e46c358f2d6ac0629861eec4a8af5d7d04f4477"
path = HERE.parent/"ProjectTailValues/study.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=VALUES:
    raise ValueError("changed value runner")
T = runpy.run_path(str(path))
E,O,V,g,bind = (T[k] for k in ("E","O","V","g","bind"))
check,read,parse,digest,encode,write = (T[k] for k in ("check","read","parse","digest","encode","write"))
R = O["trusted"](HERE/"review.py",REVIEW)
S = O["trusted"](HERE/"stage.py",STAGER)
read(HERE/"Carry.swift.in",CARRY)


def negative(values,folder,pin,evidence):
    """The frozen value study already requires the complete earlier key-only sham negative."""
    check(all(V["kv"]["stamp"](h) for h in (pin,evidence)),"external value pins")
    result = values.replay(folder,pin,evidence)
    plan,rows,files,_,end = values.collect(folder,pin)
    check(digest(encode(files))==evidence and result["cases"]==rows and len(rows)==3 and
          result["sham_comparable"] and not result["complete"] and plan["stage"]==T["STAGE"] and
          plan["keys"]==values.keys,"separate verified sham triplet required")
    a,b,c = rows
    holds = c["quality"]["quality_holds"]
    check(not a["failures"] and not b["failures"] and c["failures"]==holds and
          "birch_not_recovered" in holds and c["comparison"]["controls_match"] and
          c["comparison"]["candidate_checked"],"not a clean value negative")
    return dict(pin=pin,evidence=evidence,stage=plan["stage"],binary=plan["registered_cli"]["k32"],
                prefill=a["state"]["prefill_sha256"],final=a["state"]["final_sha256"],
                ids=c["predictions_sha256"],holds=holds),end


linked = bind(T["linked"],STAGE=STAGE)


def proof(paths,old):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"binary")
    stage = parse(read(cli.parent/"stage.json",STAGE))
    check(stage["profile"]=="question-k32" and stage["order_stage"]==O["STAGES"]["k32"]
          and stage["carry_bytes"]==R["CARRY"],"wrong singleton overlay")
    for name,h in stage["output"].items():
        O["stage"]["read"](cli.parent/name,h)
    for f,h in (("Carry.swift.in",CARRY),("stage.py",STAGER)):
        check(stage["generator"]["ProjectQuestionPrecision/"+f]==h,"source pins")
        read(HERE/f,h)
    check(read(cli.parent/"build-inputs.json")==linked(old["objects"]),"release objects")
    return {"k32":digest(cli.read_bytes())}


class Study(E["Study"]):
    def __init__(self,tokenizer,keys,values):
        source = T["Study"](tokenizer,keys)
        self.__dict__.update(vars(source))
        folder,pin,evidence = values
        self.values,self.after = negative(source,Path(folder),pin,evidence)

    def plan(self,binaries):
        old = super().plan(binaries)
        check(all(binaries["k32"]!=p["binary"] for p in (self.keys,self.values)),"reused binary")
        del old["tail"]
        index = old.pop("parent_index")
        return dict(old,study="question-precision",runner=digest(read(Path(__file__))),
                    value_runner=VALUES,key_runner=T["RUNNER"],review=REVIEW,stager=STAGER,stage=STAGE,
                    carry=CARRY,build_inputs=digest(linked(self.old["objects"])),keys=self.keys,values=self.values,
                    order_index=index,order_pin=E["PIN"],order_evidence=E["EVIDENCE"],
                    parent_pin=self.values["pin"],parent_evidence=self.values["evidence"],
                    history=[32640,32703],query_row=32703,required_exact=True,required_attention_change=True,
                    resource_caps_exclusive={"sampled_bytes":12<<30,"phys_footprint_peak_bytes":12<<30,
                                             "mlx_prefill_peak_bytes":12<<30,"boundary_mlx_rise_bytes":R["PLANE"]})

    def response(self,row,job):
        check(R["EXTRAS"]<=row.keys(),"missing singleton record")
        return O["Study"].response(self,{k:v for k,v in row.items() if k not in R["EXTRAS"]},job)

    def describe(self,job,row,proc):
        name,mode,i = job["name"],job["mode"],job["index"]
        check((name,mode)==E["SCHEDULE"][i],"mode order")
        ids = row["token_ids"]
        answer = O["grade"](self.tok,ids,self.codes,self.orders[name])
        state = R["verify"](row,name,mode)
        faults = []
        if not proc["sampled_below_12_gib"]:
            faults.append("memory")
        if max(state["mlx_prefill_peak_bytes"],row["phys_footprint_peak_bytes"])>=12<<30:
            faults.append("high_water")
        out = dict(**answer,mode=mode,token_ids=ids,state=state,failures=faults,peak_bytes=proc["sampled_peak_bytes"],
                   phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],resident_bytes=row["resident_bytes"],
                   samples=proc["samples"],exit_misses=proc["possible_exit_polls"],power=proc["power"],
                   swapouts=proc["swapouts"],elapsed_s=proc["elapsed_s"],ttft_s=row["ttft_s"],
                   first_text_s=row["first_text_s"],forced_s=row["ttft_s"]+63/row["decode_tps"])
        clean = dict(row,prompt_ids=None,text=None)
        if mode!="bf16":
            self.controls[mode] = clean
            if not state["anchor_match"]:
                faults.append("anchor_drift")
            if name=="sham" and any((state["prefill_sha256"],state["final_sha256"])!=(p["prefill"],p["final"])
                                   for p in (self.keys,self.values)):
                faults.append("prior_state_drift")
            if mode=="reference" or faults:
                return out
        ref = self.controls["reference"]
        rise = state["boundary_mlx_active_bytes"]-ref["question_precision"]["boundary_mlx_active_bytes"]
        out["boundary_mlx_rise_bytes"] = rise
        if rise>=R["PLANE"]:
            faults.append("possible_retained_plane")
        if mode=="bf16":
            base = O["grade"](self.tok,ref["token_ids"],self.codes,self.orders[name])
            out["quality"] = E["decision"](name,base,answer)
            faults.extend(out["quality"]["quality_holds"])
            if not answer["exact"]:
                faults.append("incomplete_answer")
        try:
            comparison = R["compare"](name,ref,self.controls["shadow"],clean if mode=="bf16" else None)
            out["comparison"] = comparison
            if mode=="bf16" and not comparison["changed_attention_layers"]:
                faults.append("no_attention_effect")
        except ValueError:
            faults.append("shadow_drift" if mode=="shadow" else "state_mismatch")
        return out

    def replay(self,root,pin,evidence=None,partial=False):
        out = super().replay(root,pin,evidence,partial)
        for triplet in out["triplets"]:
            j = triplet["indices"][2]
            controls = out["cases"][j-2:j+1]
            triplet["resource_observations"] = [
                dict(mode=r["mode"],sampled_bytes=r["peak_bytes"],footprint_high_water=r["phys_footprint_peak_bytes"],
                     mlx_prefill_peak=r["state"]["mlx_prefill_peak_bytes"],carry_owned=r["state"]["owned_peak_bytes"],
                     boundary_mlx_active=r["state"]["boundary_mlx_active_bytes"])
                for r in controls]
        return dict(out,parent_pin=self.values["pin"],parent_evidence=self.values["evidence"],
                    keys=self.keys,order_pin=E["PIN"],order_evidence=E["EVIDENCE"],
                    independently_qualified=False,assisted=False,hardware_visits_measured=False)


def invoke(command,*,env,**kwargs):
    check("OS_TAIL_VALUES" not in env and "OS_QUESTION_PRECISION" not in env and
          env.get("OS_EARLY_KEYS") in V["MODES"],"selector drift")
    options = dict(env)
    options["OS_QUESTION_PRECISION"] = options.pop("OS_EARLY_KEYS")
    return subprocess.Popen(command,env=options,**kwargs)


proxy = SimpleNamespace(Popen=invoke,DEVNULL=subprocess.DEVNULL,SubprocessError=subprocess.SubprocessError,
                        TimeoutExpired=subprocess.TimeoutExpired)
run = bind(E["run"],proof=proof,g=dict(g,capture=bind(E["capture"],subprocess=proxy)))


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for action in ("init","run","replay","seal"):
        p = modes.add_parser(action)
        p.add_argument("folder",type=Path)
        for name in ("--keys","--values"):
            p.add_argument(name,nargs=3,metavar=("DATA","PIN","SHA"),required=True)
        if action!="init":
            p.add_argument("--pin",required=True)
        if action!="run":
            p.add_argument("--tokenizer",type=Path,required=True)
        else:
            p.add_argument("--index",required=True,type=int,choices=range(9))
        if action in ("init","run"):
            p.add_argument("--cli",type=Path,required=True)
        if action=="seal":
            p.add_argument("--out",type=Path,required=True)
        if action=="replay":
            p.add_argument("--partial",action="store_true")
            p.add_argument("--evidence")
    a = parser.parse_args()
    os.umask(0o077)
    if a.action=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        a.tokenizer = model/"tokenizer.json"
    study = Study(a.tokenizer,a.keys,a.values)
    if a.action in ("init","run"):
        paths = {"k32":a.cli.absolute()}
    if a.action=="init":
        raw = encode(study.plan(proof(paths,study.old)))
        a.folder.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(a.folder/"plan.json",raw)
        print(digest(raw))
        return
    if a.action=="run":
        result = run(study,a.folder,a.pin,a.index,paths,model)
        print(json.dumps(dict(index=a.index,failures=result["failures"],pending=result["pending"])))
    else:
        if a.action=="seal":
            result = study.seal(a.folder,a.pin,a.out)
        else:
            check(a.partial or a.evidence,"supply sealed evidence")
            result = study.replay(a.folder,a.pin,a.evidence,a.partial)
        print(json.dumps(result,sort_keys=True,allow_nan=False,indent=2))
    if result["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Rejected question diagnostic. Verify the two negative studies, host, records and pins.") from None
