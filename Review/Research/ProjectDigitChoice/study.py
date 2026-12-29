"""Original logbook, index 43. Only an explicit supervised 'run' starts one process."""
from hashlib import sha256
from pathlib import Path
import os
import runpy
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REVIEW = "8409d463645abd4f5277b048cbf78ce2a40d947c1d01353c0acf8aed2f1e1a58"
STAGER = "c8de4c6fc35abaaa27704085272405cd087a8f353236ae1b38a1ab0388405d36"
STAGES = {"k32":"19592036f9375a5c729a0bc6e7ea58594d1458891edea1bf52c939c7ffb54c18",
          "g32":"f50db1945d51514e516decbc66c870db7256e91e344da09fd6edffc95d1a5095"}
path = HERE/"review.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=REVIEW:
    raise ValueError("review helper changed")
D = runpy.run_path(str(path))
C,R,V,O,g,bind,check,read,digest,encode,parse = (D[k] for k in
    ("C","R","V","O","g","bind","check","read","digest","encode","parse"))
N,ARMS,PROMPT,ROW,WIDTH = (D[k] for k in ("N","PROFILES","PROMPT","ROW","WIDTH"))
SCHEDULE = [(p,m) for p in ARMS for m in R["MODES"]]
read(HERE/"stage.py",STAGER)


def inputs(objects,arm):
    return encode(dict(stage=STAGES[arm],objects=dict(zip(g["OBJECTS"],objects,strict=True))))


def proof(paths,old):
    check(set(paths)==set(ARMS),"need both stages")
    bins = {}
    for arm,cli in paths.items():
        check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),
              "new executable")
        m = parse(read(cli.parent/"stage.json",STAGES[arm]))
        D["F"]["expect"](m,parent_stage=D["NATIVE"][arm],profile="digit-"+arm,
            prompts={"32704/original":PROMPT},kv_group_size=WIDTH[arm],row_bytes=ROW[arm],
            prediction_index=43,step=42,modes=list(R["MODES"]),scratch_bytes=D["SCRATCH"])
        check(m["generator"]["ProjectDigitChoice/stage.py"]==STAGER,"stager")
        for k,h in m["output"].items():
            O["stage"]["read"](cli.parent/k,h)
        check(read(cli.parent/"build-inputs.json")==inputs(old["objects"],arm),"linked objects")
        bins[arm] = digest(cli.read_bytes())
    return bins


def original(tok):
    ids,positions = O["prior"]["prompt"](tok,N,O["SEED"],records=(D["CODES"],list(D["ORIGINAL"])),
                                        document="logbook")
    raw = encode(ids)[:-1]
    V["authorize"]("original",raw)
    check(positions==[1001,5243,9809,14050,18617,22858,27424,31665],"station drift")
    return raw


class Study(C["Study"]):
    def __init__(self,tokenizer):
        self.lib = O["lib"]
        self.tok = self.lib["work"]["tokenizer"](tokenizer)
        self.data = {(N,"original"):(original(self.tok),None,None,None)}
        self.attach(D["evidence"]())
        # Reinflate both prior CLI replies using precisely this one question.
        old = SimpleNamespace(lib=self.lib,tok=self.tok,data={(N,"archive_logbook"):self.data[N,"original"]})
        old.response = lambda row,job:g["Study"].response(old,row,job)
        for arm,name,i in (("k32","k32-02",12),("g32","groups-comparison",4)):
            p,_,load = D["F"]["package"](D["F"]["ROOT"],name)
            path = (O["BANK"]/"data" if arm=="k32" else
                    D["F"]["ROOT"]/"project-cycle/evidence/groups-comparison/records")
            kept = read(path/f"{i:02}.result.json")
            check(R["same"](parse(kept),load(f"{i:02}.result.json")),"changed original")
            job = p["jobs"][i]
            row,proc,_ = g["Study"].validate(old,kept,load(f"{i:02}.trace.json"),dict(job,group=WIDTH[arm]),
                p["registered_cli"][str(job["group"])],digest(read(path/f"{i-1:02}.trace.json")),0)
            check(proc["sampled_below_12_gib"] and row["token_ids"]==self.anchors[arm],"original guard")

    def attach(self,bank):
        self.__dict__.update(bank)
        self.codes,self.orders = D["CODES"],{"original":list(D["ORIGINAL"])}
        for arm in ARMS:
            self.anchor_score(arm)

    def anchor_score(self,arm):
        return O["grade"](self.tok,self.anchors[arm],self.codes,self.orders["original"])

    def plan(self,binaries):
        check(set(binaries)==set(ARMS) and len(set(binaries.values()))==2 and
              all(R["stamp"](x) and x not in self.historic for x in binaries.values()),"two new binaries")
        jobs = []
        for i,(p,m) in enumerate(SCHEDULE):
            jobs.append(dict(index=i,group=p,name="original",mode=m,n=N,order=self.orders["original"],
                command=["probe","original.ids.json","--kv-bits","4","--max-tokens","64"],
                prompt_file_sha256=PROMPT,allocated=33792*ROW[p],anchor_sha256=O["stamp"](self.anchors[p])))
        return dict(schema=1,study="digit-choice",runner=digest(read(Path(__file__))),observer=D["SOURCE"],
            parents=self.parents,witnesses=D["INDEX_PINS"],registered_cli=binaries,jobs=jobs,
            host=self.old["host"],checkpoint=self.old["checkpoint"],inputs=self.old["inputs"],
            objects=self.old["objects"],build_inputs={p:digest(inputs(self.old["objects"],p)) for p in ARMS},
            stages=STAGES,review=REVIEW,stager=STAGER,logical=V["LOGICAL"],collector=O["COLLECTOR"],
            load=C["LOAD"],max_gap_s=g["MAX_GAP"],max_gpu_pct=15,cap_exclusive=12<<30,
            listed_ids=list(R["CHOICES"]),prediction_index=43,native_step=42,
            units="pre_argmax_bf16_logits",tie="lowest_vocabulary_id",scratch_on=D["SCRATCH"],
            earlier_k32_roots=[self.earlier[k]["sha256"] for k in ("prefill","final")],
            earlier_g32_roots=None,split=D["split"](self.anchors),near_max_bf16_steps=1,
            timing_eligible=False,release_qualified=False,eligible_for_unseen=False)

    def response(self,row,job):
        check(R["EXTRAS"]<=row.keys(),"missing observer or active audit")
        return g["Study"].response(self,{k:v for k,v in row.items() if k not in R["EXTRAS"]},
                                   dict(job,group=WIDTH[job["group"]]))

    def describe(self,job,row,proc):
        i,p,m = job["index"],job["group"],job["mode"]
        check(SCHEDULE[i]==(p,m) and job["name"]=="original","schedule drift")
        ids = row["token_ids"]
        grade = O["grade"](self.tok,ids,self.codes,self.orders["original"])
        state = D["receipt"](p,row,m)
        check(state["stop_index"]==(grade["visible_ids"] if grade["stop"] else None)
              and state["last_callback_ns"]<=proc["elapsed_s"]*1e9,"callback origin")
        faults = []
        if ids!=self.anchors[p] or grade!=self.anchor_score(p):
            faults.append("anchor_drift")
        if not proc["sampled_below_12_gib"]:
            faults.append("sampled_memory")
        if max(state["mlx_prefill_peak_bytes"],row["phys_footprint_peak_bytes"],row["resident_bytes"])>=12<<30:
            faults.append("high_water")
        active = row["active_kv"]
        if p=="k32" and active!=self.earlier:
            faults.append("historical_k32_cache_drift")
        summary = dict(**grade,token_ids=ids,mode=m,state=state,failures=faults,
            earlier_active_match=active==self.earlier if p=="k32" else None,
            peak_bytes=proc["sampled_peak_bytes"],samples=proc["samples"],exit_misses=proc["possible_exit_polls"],
            resident_bytes=row["resident_bytes"],phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],
            power=proc["power"],swapouts=proc["swapouts"],before=proc["before"])
        if m=="off":
            self.control = (i,p,active)
        else:
            k,profile,off = self.control
            check((k,profile)==(i-1,p),"missing same-profile observer-off control")
            try:
                D["KV"]["compare"](off,active)
            except ValueError:
                faults.append("off_on_cache_drift")
            if not faults:
                summary.update(off_index=k,matched_planes_per_snapshot=240,
                               decision=D["decision"](row["choice"]["records"][0],ids))
        return summary

    def replay(self,root,pin,evidence=None,partial=False):
        _,rows,files,_,_ = self.collect(root,pin)
        stamp = digest(encode(files))
        check(evidence is None or stamp==evidence,"evidence drift")
        for row in rows:
            row.setdefault("mode",SCHEDULE[row["index"]][1])
        failures = [dict(index=r["index"],codes=r["failures"]) for r in rows if r["failures"]]
        complete = len(rows)==len(SCHEDULE) and not failures
        check(rows and (partial or complete or failures),"unfinished")
        return dict(plan_sha256=pin,evidence_sha256=stamp,parents=self.parents,cases=rows,
            complete=complete,failures=failures,pending=list(range(len(rows),len(SCHEDULE))),
            contrast=D["contrast"](rows) if complete else None,units="pre_argmax_bf16_logits",
            documents=1,assisted=False,original_gate_unchanged=True,timing_eligible=False,
            eligible_for_unseen=False,release_qualified=False)


capture = bind(C["capture"],SCHEDULE=[("original",mode) for _,mode in SCHEDULE])
run = bind(O["run"],SCHEDULE=SCHEDULE,proof=proof,g=dict(g,capture=capture),FAILURES=C["CODES"])
main = bind(O["main"],Study=Study,run=run,proof=proof,SCHEDULE=SCHEDULE,ARMS=ARMS,__doc__=__doc__)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Digit observer rejected. Check sources, registration, guards and evidence.") from None
