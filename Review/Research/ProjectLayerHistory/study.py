"""Single-index opt-in layer-major K32 diagnostic. Only run starts a process."""
from hashlib import sha256
from pathlib import Path
import os
import runpy
import subprocess
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
REVIEW = "bf5bf2790585332849e1cfb8c24a55c06d38fa740670d86fb9f9aa1de95a5972"
STAGER = "aa5d658768c2809e3659be129d6898aec27bde21f95206381cf83b1658e18a8c"
SWIFT = "9bc4bf6715932781286ab54c1ffc6507732327976cbae4fbbf8477fa12b6bc32"
STAGE = "96f0d07efe72b659a9cf701a8d787b5f809e600032b4c003e06d3f65c84c0c6b"
BASE = "82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637"
LOAD = "dbb6a2e72cdf40174600d372c1b3785efcde3228e586e655cd2d212b280a9e59"
for file,pin in (("review.py",REVIEW),("stage.py",STAGER),("Layer.swift.in",SWIFT)):
    src = HERE/file
    if src.resolve()!=src or sha256(src.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed layer source")
R = runpy.run_path(str(HERE/"review.py"))
E,O,V,g,N,D,SCHEDULE,MODES,CASES = (R[k] for k in ("E","O","V","g","N","D","SCHEDULE","MODES","PREFIX"))
check,read,parse,digest,encode,write,bind = (E[k] for k in ("check","read","parse","digest","encode","write","bind"))
inputs = bind(E["inputs"],V={"STAGE":STAGE})
CODES = dict(O["FAILURES"],**{"prelaunch load":"load","resident limit":"resident",
          "callback order":"callbacks","callback origin":"callbacks","first digit visibility":"callbacks",
          "layer geometry":"geometry","selected operand":"selector","read count":"counts",
          "layer witness hashes":"seam","changed KV metadata, prefix or plane list":"planes",
          "failed process sample":"sample","MLX high water":"mlx","prompt digest":"input"})
scan = bind(O["Study"].collect,FAILURES=CODES)


def proof(paths,old):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"binary")
    record = parse(read(cli.parent/"stage.json",STAGE))
    check(record["profile"]=="layer-history" and record["k32_parent"]==BASE and
          record["kv_group_size"]==O["WIDTH"]["k32"] and record["modes"]==list(MODES) and
          record["prompts"]=={"32704/"+k:v for k,v in R["PROMPTS"].items()},"wrong stage")
    for name,pin in (("stage.py",STAGER),("Layer.swift.in",SWIFT)):
        check(record["generator"]["ProjectLayerHistory/"+name]==pin,"wrong composition")
        read(HERE/name,pin)
    for name,pin in record["output"].items():
        O["stage"]["read"](cli.parent/name,pin)
    check(read(cli.parent/"build-inputs.json")==inputs(old["objects"]),"release objects")
    return {"k32":digest(cli.read_bytes())}


def idle(x):
    check(type(x) is dict and set(x)=={"cpu_idle_pct","gpu_busy_pct"} and
          type(x["cpu_idle_pct"]) is list and len(x["cpu_idle_pct"])==2 and
          all(type(i) is int and 0<=i<=100 for i in x["cpu_idle_pct"]) and
          type(x["gpu_busy_pct"]) is int and 0<=x["gpu_busy_pct"]<=15,"prelaunch load")


def second_document(tok,records):
    """Use the same disjoint filler as scripts/project/quality.py, solely on this request."""
    words = [w for w in Path("/usr/share/dict/web2").read_text().splitlines()
             if w.isascii() and w.isalpha() and w.islower() and 5<=len(w)<=12]
    cut = N//2
    first,rest = words[:cut],words[cut:2*cut]
    check(len(rest)==cut and not set(first).intersection(rest),"dictionary vocabulary overlap")
    original = "\n".join(first)
    class Second:
        used = 0
        def encode(self,text,**options):
            if text==original:
                self.used += 1
                text = "\n".join(rest)
            return tok.encode(text,**options)
    filler = Second()
    result = O["prior"]["prompt"](filler,N,R["SEED"],records=records,document="dictionary")
    check(filler.used==1,"dictionary replacement count")
    return result


def dictionary(old):
    """Reconstruct and replay precisely the published second dictionary job, including its process."""
    codes,order = O["prior"]["records_for_seed"](R["SEED"])
    ids,starts = second_document(old.tok,(codes,order))
    raw = encode(ids)[:-1]
    check(digest(raw)==R["PROMPTS"][D] and starts==[1000,5242,9809,14050,18616,22858,27424,31665],
          "dictionary drift")
    old.data[N,D] = (raw,None,None,None)
    idx = parse(read(O["BANK"]/"index.json",O["INDEX"]))
    def load(key):
        f = "06."+key+".json"
        return read(O["BANK"]/"data"/f,idx["files"][f])
    prev = idx["files"]["05.trace.json"]
    check(load("attempt")==encode(dict(index=6,plan=O["OLD"],previous=prev)),"dictionary chain")
    job = old.old["jobs"][6]
    row,proc,_ = old.validate(load("result"),parse(load("trace")),job,old.old["registered_cli"]["k32"],prev,0)
    check(row["token_ids"]==R["anchor"](D) and proc["sampled_below_12_gib"],"dictionary anchor")
    return codes,list(order)


class Study(O["Study"]):
    def __init__(self,tokenizer):
        old = O["Study"](tokenizer)
        self.order_plan,self.after = E["parent"](old)
        self.lib,self.tok,self.old = old.lib,old.tok,old.old
        self.orders = dict(old.orders)
        self.codes = {name:old.codes for name in E["CASES"]}
        self.codes[D],self.orders[D] = dictionary(old)
        self.data = {(N,name):old.data[N,name] for name in CASES}
        for k in CASES:
            check(digest(self.data[N,k][0])==R["PROMPTS"][k],"unregistered question")
            score = self.grade(k,R["anchor"](k))
            check((score["correct_positions"],score["visible_ids"],score["exact"],score["stop"])==
                  ({"sham":6,"original":7}.get(k,8),48 if k in ("sham","original") else 55,
                   k in (D,"exchange"),151645),"anchor scorer")

    def grade(self,name,ids):
        return O["grade"](self.tok,ids,self.codes[name],self.orders[name])

    def plan(self,binaries):
        check(set(binaries)=={"k32"} and R["stamp"](binaries["k32"]) and
              all(binaries["k32"] not in p["registered_cli"].values() for p in (self.old,self.order_plan)),
              "new executable required")
        jobs = [dict(index=i,name=name,mode=mode,n=N,group="k32",order=list(self.orders[name]),
                     command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                     prompt_file_sha256=R["PROMPTS"][name],allocated=V["ROUTE"]["kv_allocated_bytes"],
                     anchor_sha256=O["stamp"](R["anchor"](name)))
                for i,(name,mode) in enumerate(SCHEDULE)]
        return dict(schema=1,study="layer-history",runner=digest(read(HERE/"study.py")),review=REVIEW,
                    study_base=R["BASE"],stager=STAGER,swift=SWIFT,stage=STAGE,k32_stage=BASE,
                    parent_pin=E["PIN"],parent_evidence=E["EVIDENCE"],k32_pin=O["OLD"],
                    k32_evidence=O["EVIDENCE"],clock=R["CLOCK"],registered_cli=binaries,
                    inputs=self.old["inputs"],objects=self.old["objects"],host=self.old["host"],
                    checkpoint=self.old["checkpoint"],build_inputs=digest(inputs(self.old["objects"])),
                    jobs=jobs,budgets={mode:R["budget"](mode) for mode in MODES},max_gpu_pct=15,
                    max_gap_s=g["MAX_GAP"],cap_exclusive=R["LIMIT"],timeout_s=g["TTL"],
                    protected_prefix=CASES,required_stop_index=55,required_exact=True,
                    control_64_ids_and_all_planes=True,halt_on_first_failure=True,assisted=False,
                    release_qualified=False,timing_eligible=False,eligible_for_unseen=False)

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
        check(R["EXTRAS"]<=row.keys(),"missing layer fields")
        return super().response({k:v for k,v in row.items() if k not in R["EXTRAS"]},job)

    def describe(self,job,row,proc):
        name,mode = job["name"],job["mode"]
        check((name,mode)==SCHEDULE[job["index"]],"wrong mode")
        ids = row["token_ids"]
        answer = self.grade(name,ids)
        state = R["verify"](row,name,mode)
        check(answer["predictions_sha256"]==state["predictions_sha256"] and answer["stop"]==state["stop_id"]
              and state["last_callback_ns"]<=proc["elapsed_s"]*1e9,"callback origin")
        prior = R["anchor"](name)
        first = state["first_difference"]
        prev_stop = self.grade(name,prior)["visible_ids"]
        failures = []
        if not proc["sampled_below_12_gib"]:
            failures.append("memory")
        if max(state["mlx_peak_bytes"],row["phys_footprint_peak_bytes"],row["resident_bytes"])>=R["LIMIT"]:
            failures.append("high_water")
        out = dict(**answer,mode=mode,token_ids=ids,state=state,failures=failures,
                   first_difference_through_stop=first if first is not None and
                       first<=min(prev_stop,answer["visible_ids"]) else None,
                   differences_vs_anchor=[i for i in range(64) if ids[i]!=prior[i]],
                   prior_stop_index=prev_stop,callback_ns=row["callback_ns"],
                   peak_bytes=proc["sampled_peak_bytes"],phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],
                   resident_bytes=row["resident_bytes"],samples=proc["samples"],exit_misses=proc["possible_exit_polls"],
                   power=proc["power"],before=proc["before"],swapouts=proc["swapouts"],elapsed_s=proc["elapsed_s"],
                   ttft_s=row["ttft_s"],first_text_s=row["first_text_s"])
        if mode!="bf16":
            if mode=="reference":
                self.controls = {}
            self.controls[mode] = dict(row,prompt_ids=None,text=None)
            if not state["anchor_match"]:
                failures.append("anchor_drift")
            if mode=="reference":
                return out
        ref = self.controls["reference"]
        comp = R["compare"](ref,row,candidate=mode=="bf16")
        out["comparison"] = comp
        failures.extend(comp["state_holds"])
        if mode=="bf16":
            comp["first_seam_contrast"] = R["seam_match"](self.controls["rounded"],row)
            if not comp["first_seam_contrast"]:
                failures.append("seam_mismatch")
            out["quality"] = R["quality"](name,self.grade(name,ref["token_ids"]),answer,ids)
            failures.extend(out["quality"]["quality_holds"])
        return out

    def replay(self,root,pin,evidence=None,partial=False):
        _,rows,files,_,_ = self.collect(root,pin)
        stamp = digest(encode(files))
        check(evidence is None or evidence==stamp,"evidence drift")
        failures = []
        for r in rows:
            i = r["index"]
            r.setdefault("mode",SCHEDULE[i][1])
            if r["failures"]:
                failures.append(dict(index=i,name=r["name"],mode=r["mode"],codes=r["failures"],
                                     phase=r.get("phase","scored" if "token_ids" in r else "interrupted")))
        complete = len(rows)==len(SCHEDULE) and not failures
        check(partial or complete or failures,"unfinished")
        triplets = []
        for start in range(0,len(rows),3):
            trial = rows[start:start+3]
            success = len(trial)==3 and not trial[-1]["failures"]
            triplets.append(dict(name=trial[0]["name"],indices=[r["index"] for r in trial],accepted=success,
                                 controls_match=len(trial)>=2 and all(not r["failures"] for r in trial[:2]),
                                 quality=trial[-1].get("quality")))
        return dict(plan_sha256=pin,evidence_sha256=stamp,stage=STAGE,complete=complete,
                    parent_pin=E["PIN"],parent_evidence=E["EVIDENCE"],k32_pin=O["OLD"],k32_evidence=O["EVIDENCE"],
                    first_failure=failures[0] if failures else None,failures=failures,cases=rows,triplets=triplets,
                    pending=list(range(len(rows),len(SCHEDULE))),documents_planned=2,questions_planned=4,
                    assisted=False,supplied_history=False,original_gate_unchanged=True,
                    release_qualified=False,eligible_for_unseen=False,timing_eligible=False,
                    clock="forced callbacks from runTurn start in nanoseconds, including instrumentation")


def capture(study,cli,model,job,binary,previous,temp):
    mode = job["mode"]
    check((job["name"],mode)==SCHEDULE[job["index"]] and
          digest(study.data[N,job["name"]][0])==R["PROMPTS"][job["name"]],"request")
    check(os.environ.get("OS_REQUIRE_POWER")=="1","AC supervisor")
    measure = O["trusted"](HERE.parents[1]/"scripts/compare.py",LOAD)["pre_run_load"]
    api = study.lib
    readings = []
    def inspect(model,cli):
        value = api["reg"]["inspect"](model,cli)
        if not readings:
            readings.append(measure())
            idle(readings[0])
        return value
    def observe(pid,start):
        sample = api["driver"]["observe"](pid,start)
        if api["classic"]["estimate"](sample)>=R["LIMIT"]:
            raise RuntimeError("resident limit")
        return sample
    def invoke(command,*,env,**kwargs):
        check("OS_LAYER_HISTORY" not in env and env["OS_CORE_QUEUE"]==env["OS_LOCAL_M5_QUEUE"]=="1","selector")
        return subprocess.Popen(command,env=dict(env,OS_LAYER_HISTORY=mode,OS_REQUIRE_POWER="1"),**kwargs)
    wrapped = dict(api,reg=dict(api["reg"],inspect=inspect),driver=dict(api["driver"],observe=observe))
    proxy = SimpleNamespace(Popen=invoke,DEVNULL=subprocess.DEVNULL,SubprocessError=subprocess.SubprocessError,
                            TimeoutExpired=subprocess.TimeoutExpired)
    device = bind(g["capture"],subprocess=proxy)
    kept,t = device(SimpleNamespace(lib=wrapped,data=study.data,response=study.response),
                    cli,model,job,binary,previous,temp)
    return kept,dict(t,before=readings[0])


run = bind(O["run"],SCHEDULE=SCHEDULE,proof=proof,g=dict(g,capture=capture),FAILURES=CODES)
main = bind(E["main"],__doc__=__doc__,Study=Study,SCHEDULE=SCHEDULE,proof=proof,run=run)
if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Layer-history check rejected. Check the source, study pins and platform.") from None
