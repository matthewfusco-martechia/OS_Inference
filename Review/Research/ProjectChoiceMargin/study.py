"""Single-ordinal observer of two unassisted K32 choices. Only 'run' can launch."""
from hashlib import sha256
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
HELPER = "e6d6cd5779e7c750563face62fd866c1dc69f616ae30ef0affd97da61322b67e"
STAGER = "617d15e40b55919be5a9020afb260f394c2a2e3dd8b5648ced3f23c3938cc84e"
SWIFT = "09c455651d01e64f35af91715f391313c68ca6b0c3cfc3d9e499948ce969b16e"
STAGE = "bcefcf8ff6f51f164b89ab0017321180349e96f96da8e713ed7660a2b33fab4c"
REVIEW = "bf0453872920da44ba0827971cab425e5a28ffd8d920454a6d419131df912c68"
LOAD = "dbb6a2e72cdf40174600d372c1b3785efcde3228e586e655cd2d212b280a9e59"
path = HERE.parent/"ProjectEarlyRetrievalCheck/study.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=HELPER:
    raise ValueError("collector dependency changed")
E = runpy.run_path(str(path))
O,V,g,bind,check,read,parse,digest,encode = (E[k] for k in ("O","V","g","bind","check","read","parse","digest","encode"))
R = O["trusted"](HERE/"review.py",REVIEW)
read(HERE/"stage.py",STAGER)
read(HERE/"Margin.swift.in",SWIFT)
SCHEDULE = [(name,mode) for name in E["CASES"] for mode in R["MODES"]]
CODES = dict(O["FAILURES"],**{"prelaunch load":"load","resident limit":"resident",
    "choice receipt":"witness","greedy argmax":"argmax","rank counts":"ranks",
    "callback origin":"callbacks","callback order":"callbacks"})
scan = bind(O["Study"].collect,FAILURES=CODES)
base_plan = bind(E["Study"].plan,SCHEDULE=SCHEDULE)
linked = bind(E["inputs"],V={"STAGE":STAGE})


def proof(paths,old):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"executable")
    m = parse(read(cli.parent/"stage.json",STAGE))
    check(m["profile"]=="choice-k32" and m["order_stage"]==O["STAGES"]["k32"]
          and m["kv_group_size"]==O["WIDTH"]["k32"] and m["modes"]==list(R["MODES"])
          and m["prompts"]=={"32704/"+n:h for n,h in V["PROMPTS"].items()}
          and m["prediction_indices"]==list(R["INDICES"]) and m["scratch_bytes"]==R["SCRATCH"],
          "scope")
    for k,h in (("stage.py",STAGER),("Margin.swift.in",SWIFT)):
        check(m["generator"]["ProjectChoiceMargin/"+k]==h,"generator")
        read(HERE/k,h)
    for k,h in m["output"].items():
        O["stage"]["read"](cli.parent/k,h)
    check(read(cli.parent/"build-inputs.json")==linked(old["objects"]),"linked objects")
    return {"k32":digest(cli.read_bytes())}


def idle(x):
    check(type(x) is dict and set(x)=={"cpu_idle_pct","gpu_busy_pct"} and
          type(x["cpu_idle_pct"]) is list and len(x["cpu_idle_pct"])==2 and
          all(type(t) is int and 0<=t<=100 for t in x["cpu_idle_pct"]) and
          type(x["gpu_busy_pct"]) is int and 0<=x["gpu_busy_pct"]<=15,"prelaunch load")


class Study(E["Study"]):
    def plan(self,binaries):
        p = base_plan(self,binaries)
        del p["tail"],p["required_gains"]
        return dict(p,study="choice-margin",runner=digest(read(Path(__file__))),helper=HELPER,
            review=REVIEW,callbacks=R["CALLBACKS"],stage=STAGE,stager=STAGER,swift=SWIFT,load=LOAD,
            build_inputs=digest(linked(self.old["objects"])),indices=list(R["INDICES"]),native_steps=[41,47],
            listed_ids=list(R["CHOICES"]),comparisons=[[17,22],[220,151645]],scratch_on=R["SCRATCH"],
            scratch_off=0,units="pre_argmax_bf16_logits",tie="lowest_vocabulary_id",
            gap="equal_adjacent_or_multiple_bf16_steps",max_gpu_pct=15,cap_exclusive=12<<30,
            natural_scores_only=True,require_forced_and_active_match=True,timing_eligible=False)

    def collect(self,root,pin):
        self.control = None
        return scan(self,root,pin)

    def validate(self,raw,trace,job,binary,previous,end):
        t = dict(trace)
        before = t.pop("before")
        idle(before)
        row,proc,stop = super().validate(raw,t,job,binary,previous,end)
        return row,dict(proc,before=before),stop

    def response(self,row,job):
        check(R["EXTRAS"]<=row.keys(),"missing observer")
        return O["Study"].response(self,{k:v for k,v in row.items() if k not in R["EXTRAS"]},job)

    def describe(self,job,row,proc):
        i,name,mode = job["index"],job["name"],job["mode"]
        check(SCHEDULE[i]==(name,mode),"observer schedule")
        ids = row["token_ids"]
        grade = O["grade"](self.tok,ids,self.codes,self.orders[name])
        state = R["validate"](row,name,mode)
        check(grade["stop"]==(ids[state["stop_index"]] if state["stop_index"] is not None else None)
              and state["last_callback_ns"]<=proc["elapsed_s"]*1e9,"callback origin")
        faults = []
        if not state["anchor_match"]:
            faults.append("anchor_drift")
        if not proc["sampled_below_12_gib"]:
            faults.append("sampled_memory")
        if max(state["mlx_prefill_peak_bytes"],row["phys_footprint_peak_bytes"],row["resident_bytes"])>=12<<30:
            faults.append("high_water")
        out = dict(**grade,mode=mode,token_ids=ids,state=state,failures=faults,
                   peak_bytes=proc["sampled_peak_bytes"],samples=proc["samples"],
                   exit_misses=proc["possible_exit_polls"],before=proc["before"],power=proc["power"],
                   swapouts=proc["swapouts"],resident_bytes=row["resident_bytes"],
                   phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"])
        clean = dict(row,prompt_ids=None,text=None)
        if mode=="off":
            self.control = (i,name,clean)
        else:
            k,case,off = self.control
            check((k,case)==(i-1,name),"missing off control")
            try:
                V["kv"]["compare"](off["active_kv"],clean["active_kv"])
            except ValueError:
                faults.append("cache_drift")
            if not faults:
                # Computed only after generation and solely in the offline scorer.
                text = " ".join(self.codes[t] for t in self.orders[name])
                expected = [220 if c==" " else 15+int(c) for c in text]
                out["decisions"] = R["compare"](name,off,clean,expected)
                out["off_index"] = k
                out["matching_planes_per_snapshot"] = 240
        return out

    def replay(self,root,pin,evidence=None,partial=False):
        _,rows,files,_,_ = self.collect(root,pin)
        sha = digest(encode(files))
        check(evidence is None or evidence==sha,"evidence drift")
        for r in rows:
            r.setdefault("mode",SCHEDULE[r["index"]][1])
        failures = [dict(index=r["index"],codes=r["failures"]) for r in rows if r["failures"]]
        complete = len(rows)==len(SCHEDULE) and not failures
        check(rows and (complete or partial or failures),"unfinished")
        pairs = []
        for i in range(1,len(rows),2):
            a,b = rows[i-1:i+1]
            if "decisions" in b:
                pairs.append(dict(name=b["name"],indices=[i-1,i],scratch_delta_bytes=R["SCRATCH"],
                    sampled_delta_bytes=b["peak_bytes"]-a["peak_bytes"],
                    footprint_delta_bytes=b["phys_footprint_peak_bytes"]-a["phys_footprint_peak_bytes"],
                    correct_positions=b["correct_positions"],exact=b["exact"],stop_index=b["state"]["stop_index"],
                    first_wrong_index=next((d["index"] for d in b["decisions"] if d.get("first_error_here")),None),
                    decisions=b["decisions"]))
        return dict(plan_sha256=pin,evidence_sha256=sha,parent_pin=E["PIN"],parent_evidence=E["EVIDENCE"],
                   complete=complete,failures=failures,cases=rows,pairs=pairs,pending=list(range(len(rows),6)),
                   documents=1,assisted=False,timing_eligible=False,release_qualified=False,
                   eligible_for_unseen=False,original_gate_unchanged=True,units="pre_argmax_bf16_logits")


def capture(study,cli,model,job,binary,previous,temp):
    check(os.getenv("OS_REQUIRE_POWER")=="1" and SCHEDULE[job["index"]]==(job["name"],job["mode"]),
          "supervision")
    V["authorize"](job["name"],study.data[R["N"],job["name"]][0])
    pre = O["trusted"](HERE.parents[1]/"scripts/compare.py",LOAD)["pre_run_load"]
    api,checks = study.lib,[]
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
    def launch(command,*,env,**kwargs):
        check("OS_CHOICE_MARGIN" not in env,"unexpected selector")
        return subprocess.Popen(command,env=dict(env,OS_CHOICE_MARGIN=job["mode"],OS_REQUIRE_POWER="1"),**kwargs)
    process = SimpleNamespace(Popen=launch,DEVNULL=subprocess.DEVNULL,TimeoutExpired=subprocess.TimeoutExpired,
                              SubprocessError=subprocess.SubprocessError)
    hooked = dict(api,reg=dict(api["reg"],inspect=inspect),driver=dict(api["driver"],observe=observe))
    local = SimpleNamespace(lib=hooked,data=study.data,response=study.response)
    kept,t = bind(g["capture"],subprocess=process)(local,cli,model,job,binary,previous,temp)
    check(len(checks)==1,"prelaunch load")
    return kept,dict(t,before=checks[0])


run = bind(O["run"],proof=proof,SCHEDULE=SCHEDULE,g=dict(g,capture=capture),FAILURES=CODES)
main = bind(E["main"],Study=Study,run=run,proof=proof,SCHEDULE=SCHEDULE,__doc__=__doc__)

if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Choice observer rejected. Check ordering, source, pins, receipts and safety guards.") from None
