"""Prior-generated-row K/V diagnostic. Only an explicit, single-index run can launch."""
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
QUESTION = "496717e969662a820c5dbe88c7c6a52a37b76c4fd6e8a98f55a787aed975198d"
STAGER = "029aad121b396f7a175079ec9a67557210dc6cca8dce5abe71d788a0cca5799b"
SWIFT = "03065de72aa9817fd0257696dd871919e00088efe0bb7fdfacad52252ddf44c9"
METAL = "442632cb815f5033c8ef27725f8382c34e05b6e73c19860497378b521f613800"
STAGE = "88046a383aeb663316a941111ac77348a5969286a20ee86716795b8401bb09d5"
REVIEW = "ac0ff5ec0f9e4db11bc3821df2e2938217bbd92b301a182afc4330cd26ffb324"
LOAD = "dbb6a2e72cdf40174600d372c1b3785efcde3228e586e655cd2d212b280a9e59"
path = HERE.parent/"ProjectQuestionPrecision/study.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=QUESTION:
    raise ValueError("changed conditional parent")
Q = runpy.run_path(str(path))
E,T,O,V,g,bind = (Q[k] for k in ("E","T","O","V","g","bind"))
check,read,parse,digest,encode,write = (Q[k] for k in ("check","read","parse","digest","encode","write"))
R = O["trusted"](HERE/"review.py",REVIEW)
S = O["trusted"](HERE/"stage.py",STAGER)
SOURCES = {"stage.py":STAGER,"History.swift.in":SWIFT,"History.metal.in":METAL}
for k,v in SOURCES.items():
    read(HERE/k,v)
linked = bind(T["linked"],STAGE=STAGE)
FROZEN = {"sham":42,"original":48,"exchange":56}  # zero based, including exchange stop
CODES = dict(O["FAILURES"],**{"prelaunch load":"load","resident limit":"resident",
             "callback order":"callbacks","callback origin":"callbacks","first digit visibility":"callbacks",
             "history layout or consumed IDs":"receipt","sample count":"sample_count"})
scan = bind(O["Study"].collect,FAILURES=CODES)


def negative(q,folder,pin,evidence):
    """Recompute all prior questions through the pinned parent chain, never import from data."""
    check(all(V["kv"]["stamp"](h) for h in (pin,evidence)),"external question pins")
    result = q.replay(folder,pin,evidence)
    plan,rows,files,_,end = q.collect(folder,pin)
    check(digest(encode(files))==evidence and result["cases"]==rows and len(rows)==3
          and not result["complete"] and plan["stage"]==Q["STAGE"] and plan["keys"]==q.keys
          and plan["values"]==q.values,"need intact question triplet")
    a,b,c = rows
    holds = c.get("quality",{}).get("quality_holds",[])
    comp = c.get("comparison") or {}
    check(not a["failures"] and not b["failures"] and c["failures"]==holds+["incomplete_answer"] and
          "birch_not_recovered" in holds and comp.get("candidate_checked") and comp["controls_match"] and
          comp["changed_attention_layers"],"not a scored question negative")
    return dict(pin=pin,evidence=evidence,stage=plan["stage"],binary=plan["registered_cli"]["k32"],
                prefill=a["state"]["prefill_sha256"],final=a["state"]["final_sha256"],
                ids=c["predictions_sha256"],holds=holds),end


def proof(paths,old):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"binary")
    receipt = parse(read(cli.parent/"stage.json",STAGE))
    check(receipt["profile"]=="generated-k32" and receipt["order_stage"]==O["STAGES"]["k32"] and
          receipt["prompts"]=={"32704/"+k:h for k,h in V["PROMPTS"].items()} and
          receipt["previous_only"] is True and receipt["modes"]==list(V["MODES"]),"unregistered route")
    for name,h in SOURCES.items():
        check(receipt["generator"]["ProjectGeneratedHistory/"+name]==h,"source pins")
        read(HERE/name,h)
    for name,h in receipt["output"].items():
        O["stage"]["read"](cli.parent/name,h)
    check(read(cli.parent/"build-inputs.json")==linked(old["objects"]),"release objects")
    return {"k32":digest(cli.read_bytes())}


def idle(x):
    check(type(x) is dict and set(x)=={"cpu_idle_pct","gpu_busy_pct"} and
          type(x["cpu_idle_pct"]) is list and len(x["cpu_idle_pct"])==2 and
          all(type(i) is int and 0<=i<=100 for i in x["cpu_idle_pct"]) and
          type(x["gpu_busy_pct"]) is int and 0<=x["gpu_busy_pct"]<=15,"prelaunch load")


class Study(E["Study"]):
    def __init__(self,tokenizer,keys,values,question):
        q = Q["Study"](tokenizer,keys,values)
        self.__dict__.update(vars(q))
        root,pin,sha = question
        self.question,self.after = negative(q,Path(root),pin,sha)

    def plan(self,binaries):
        p = super().plan(binaries)
        check(all(binaries["k32"]!=m["binary"] for m in (self.keys,self.values,self.question)),"old binary")
        del p["tail"]
        idx = p.pop("parent_index")
        return dict(p,study="generated-history",runner=digest(read(Path(__file__))),
                    question_runner=QUESTION,value_runner=Q["VALUES"],key_runner=T["RUNNER"],
                    review=REVIEW,stager=STAGER,sources=SOURCES,stage=STAGE,load=LOAD,
                    build_inputs=digest(linked(self.old["objects"])),order_index=idx,
                    order_pin=E["PIN"],order_evidence=E["EVIDENCE"],keys=self.keys,values=self.values,
                    question=self.question,parent_pin=self.question["pin"],parent_evidence=self.question["evidence"],
                    required_exact=True,required_stop_index=55,required_control_prefix=FROZEN,
                    max_gpu_pct=15,cap_exclusive=12<<30,prior_pairs=R["PAIRS"],boundary_pairs=R["BOUNDARY"],
                    first_eligible_prediction=2,source_tokens="own_previous_only",supplied_history=False,
                    sidecar_bytes=R["PAYLOAD"],witness_bytes=R["WITNESS"],max_jobs=len(E["SCHEDULE"]))

    def collect(self,root,pin):
        self.controls = {}
        return scan(self,root,pin)

    def validate(self,raw,trace,job,binary,previous,end):
        t = dict(trace)
        before = t.pop("before")
        idle(before)
        row,proc,end = super().validate(raw,t,job,binary,previous,end)
        return row,dict(proc,before=before),end

    def response(self,row,job):
        check(R["EXTRAS"]<=row.keys(),"missing history record")
        return O["Study"].response(self,{k:v for k,v in row.items() if k not in R["EXTRAS"]},job)

    def describe(self,job,row,proc):
        name,mode,i = job["name"],job["mode"],job["index"]
        check((name,mode)==E["SCHEDULE"][i],"mode order")
        ids = row["token_ids"]
        answer = O["grade"](self.tok,ids,self.codes,self.orders[name])
        state = R["verify"](row,name,mode)
        faults = []
        check(answer["predictions_sha256"]==state["predictions_sha256"] and
              answer["stop"]==state["stop_id"] and state["last_callback_ns"]<=proc["elapsed_s"]*1e9,
              "callback origin")
        anchor = V["anchors"](name)
        diffs = [j for j in range(64) if ids[j]!=anchor[j]]
        first = diffs[0] if diffs else None
        prior_stop = next(j for j,t in enumerate(anchor) if t in R["STOPS"])
        visible_end = min(prior_stop,answer["visible_ids"])
        if not proc["sampled_below_12_gib"]:
            faults.append("memory")
        if max(state["mlx_prefill_peak_bytes"],row["phys_footprint_peak_bytes"],row["resident_bytes"])>=12<<30:
            faults.append("high_water")
        out = dict(**answer,mode=mode,token_ids=ids,state=state,failures=faults,peak_bytes=proc["sampled_peak_bytes"],
                   first_difference_from_order=first,all_differences_from_order=diffs,
                   first_difference_through_stop=first if first is not None and first<=visible_end else None,
                   first_difference_callback_ns=row["callback_ns"][first] if diffs else None,
                   phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],resident_bytes=row["resident_bytes"],
                   samples=proc["samples"],exit_misses=proc["possible_exit_polls"],power=proc["power"],
                   before=proc["before"],swapouts=proc["swapouts"],elapsed_s=proc["elapsed_s"],
                   ttft_s=row["ttft_s"],first_text_s=row["first_text_s"],callback_ns=row["callback_ns"])
        clean = dict(row,prompt_ids=None,text=None)
        if mode!="bf16":
            self.controls[mode] = clean
            if not state["anchor_match"]:
                faults.append("anchor_drift")
            if name=="sham" and any((state["prefill_sha256"],state["final_sha256"])!=(p["prefill"],p["final"])
                                   for p in (self.keys,self.values,self.question)):
                faults.append("prior_state_drift")
            if mode=="reference" or faults:
                return out
        ref = self.controls["reference"]
        if mode=="bf16":
            old = ref["token_ids"]
            base = O["grade"](self.tok,old,self.codes,self.orders[name])
            out["quality"] = E["decision"](name,base,answer)
            faults.extend(out["quality"]["quality_holds"])
            if not answer["exact"] or state["stop_index"]!=55:
                faults.append("incomplete_or_changed_format")
            cutoff = FROZEN[name]
            if old[:cutoff]!=ids[:cutoff]:
                faults.append("prefix_shift")
        try:
            out["comparison"] = R["compare"](name,ref,self.controls["shadow"],clean if mode=="bf16" else None)
        except ValueError as exc:
            faults.append("shadow_drift" if mode=="shadow" else
                          "no_witness" if str(exc)=="no pre-decision operand contrast" else "state_mismatch")
        return out

    def replay(self,root,pin,evidence=None,partial=False):
        out = super().replay(root,pin,evidence,partial)
        for t in out["triplets"]:
            start,_,stop = t["indices"]
            t["observations"] = [dict(mode=r["mode"],first_difference=r["first_difference_from_order"],
                  stop_callback_ns=r["state"]["stop_callback_ns"],forced_callback_ns=r["state"]["last_callback_ns"],
                  sampled_bytes=r["peak_bytes"],footprint_high_water=r["phys_footprint_peak_bytes"],
                  mlx_prefill_peak=r["state"]["mlx_prefill_peak_bytes"],payload_bytes=r["state"]["sidecar_bytes"],
                  witness_bytes=r["state"]["witness_bytes"]) for r in out["cases"][start:stop+1]]
        return dict(out,parent_pin=self.question["pin"],parent_evidence=self.question["evidence"],
                    keys=self.keys,values=self.values,question=self.question,
                    order_pin=E["PIN"],order_evidence=E["EVIDENCE"],independently_qualified=False,
                    assisted=False,supplied_history=False,clock="DispatchTime from runTurn start in ns")


def invoke(command,*,env,**kwargs):
    check(not {"OS_TAIL_VALUES","OS_QUESTION_PRECISION","OS_GENERATED_HISTORY"}.intersection(env)
          and env.get("OS_EARLY_KEYS") in V["MODES"],"selector drift")
    options = dict(env,OS_REQUIRE_POWER="1")
    options["OS_GENERATED_HISTORY"] = options.pop("OS_EARLY_KEYS")
    return subprocess.Popen(command,env=options,**kwargs)


proxy = SimpleNamespace(Popen=invoke,DEVNULL=subprocess.DEVNULL,SubprocessError=subprocess.SubprocessError,
                        TimeoutExpired=subprocess.TimeoutExpired)
device = bind(E["capture"],subprocess=proxy)


def capture(study,*args):
    check(os.environ.get("OS_REQUIRE_POWER")=="1","AC supervisor")
    pre = O["trusted"](HERE.parents[1]/"scripts/compare.py",LOAD)["pre_run_load"]
    api = study.lib
    checks = []
    def inspect(model,cli):
        result = api["reg"]["inspect"](model,cli)
        if not checks:
            checks.append(pre())
            idle(checks[0])
        return result
    def observe(pid,start):
        sample = api["driver"]["observe"](pid,start)
        if api["classic"]["estimate"](sample)>=12<<30:
            raise RuntimeError("resident limit")
        return sample
    hooked = dict(api,reg=dict(api["reg"],inspect=inspect),driver=dict(api["driver"],observe=observe))
    kept,t = device(SimpleNamespace(lib=hooked,data=study.data,response=study.response),*args)
    return kept,dict(t,before=checks[0])


run = bind(E["run"],proof=proof,g=dict(g,capture=capture),FAILURES=CODES)


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for action in ("init","run","replay","seal"):
        p = modes.add_parser(action)
        p.add_argument("folder",type=Path)
        for name in ("--keys","--values","--question"):
            p.add_argument(name,nargs=3,metavar=("DATA","PIN","SHA"),required=True)
        if action!="init":
            p.add_argument("--pin",required=True)
        if action!="run":
            p.add_argument("--tokenizer",type=Path,required=True)
        else:
            p.add_argument("--index",required=True,type=int,choices=range(len(E["SCHEDULE"])))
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
    study = Study(a.tokenizer,a.keys,a.values,a.question)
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
        raise SystemExit("History diagnostic rejected. Verify three negatives, receipts, registration, host and guards.") from None
