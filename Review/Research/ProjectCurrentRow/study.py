"""Fresh K32 current-row test on the original 32K logbook. Only an explicit run starts work."""
from hashlib import sha256
from pathlib import Path
import os
import runpy
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STAGE = "5c0b39dd01b166742e3a42eeb3eef502380c71e74e66fb1c3e406a04b4aa75e5"
REVIEW = "d5166ebe2df376b981170d433e30e5abb66c3bd16af320c27306ddc4fa885b83"
SOURCES = {
    "stage.py":"43850be63f85e7057ee48a074011a0a182dd91f3effa287f63dd062d642f8b5f",
    "Current.metal.in":"e5f4791012c58534a627c9d9e49448d8d0be03c415520f5a21b8e5b44856ef44",
    "Current.swift.in":"16c2064e86bf9880c7b1683e58d685d4f801803f5f9a23ebd391f9cce970757c",
}
for name,pin in dict(SOURCES,**{"review.py":REVIEW}).items():
    path = HERE/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed current-row source")
V = runpy.run_path(str(HERE/"review.py"))
S,D,C,R,F,O,g,N,P,bind,check,read,digest,encode,parse,MODES = (V[k] for k in
    ("S","D","C","R","F","O","g","N","P","bind","check","read","digest","encode","parse","MODES"))
E = C["E"]
SCHEDULE = [("original",m) for m in MODES]


def inputs(objects):
    check(len(objects)==len(g["OBJECTS"])==20,"twenty pinned Release objects")
    return encode(dict(stage=STAGE,objects=dict(zip(g["OBJECTS"],objects,strict=True))))


def proof(paths,old):
    cli = paths["k32"]
    check(set(paths)=={"k32"} and cli.resolve()==cli and cli.name=="oscilla" and
          cli.is_file() and os.access(cli,os.X_OK),"new executable required")
    stage = parse(read(cli.parent/"stage.json",STAGE))
    F["expect"](stage,profile="current-k32",digit_stage=S["STAGES"]["k32"],modes=list(MODES),
                prompts={"32704/original":P},row_bytes=48640,kv_group_size=dict(key=32,value=64),
                prediction_index=48,step=47,position=32751,scratch_bytes=V["BYTES"])
    for name,h in SOURCES.items():
        check(stage["generator"]["ProjectCurrentRow/"+name]==h,"generator")
        read(HERE/name,h)
    for name,h in stage["output"].items():
        O["stage"]["read"](cli.parent/name,h)
    check(read(cli.parent/"build-inputs.json")==inputs(old["objects"]),"Release object identity")
    return {"k32":digest(cli.read_bytes())}


class Study(S["Study"]):
    def attach(self,bank):
        super().attach(bank)
        self.prior = V["historical"](bank)

    def plan(self,binaries):
        check(set(binaries)=={"k32"} and R["stamp"](binaries["k32"]) and binaries["k32"] not in self.historic,
              "require separate executable")
        jobs = [dict(index=i,group="k32",name=name,mode=mode,n=N,order=self.orders[name],
                     command=["probe","original.ids.json","--kv-bits","4","--max-tokens","64"],
                     prompt_file_sha256=P,allocated=33792*48640,anchor_sha256=O["stamp"](self.anchors["k32"]))
                for i,(name,mode) in enumerate(SCHEDULE)]
        return dict(schema=1,study="current-row",review=REVIEW,observer=V["DIGITS"],sources=SOURCES,
            runner=digest(read(Path(__file__))),parents=self.parents,witnesses=D["INDEX_PINS"],
            precision=F["C"]["PRECISION"],precision_evidence=self.prior["precision_evidence"],
            bf16_ids=O["stamp"](self.prior["full"]),registered_cli=binaries,jobs=jobs,stage=STAGE,
            host=self.old["host"],checkpoint=self.old["checkpoint"],inputs=self.old["inputs"],
            objects=self.old["objects"],build_inputs=digest(inputs(self.old["objects"])),
            logical=S["V"]["LOGICAL"],collector=O["COLLECTOR"],load=C["LOAD"],max_gap_s=g["MAX_GAP"],
            max_gpu_pct=15,cap_exclusive=12<<30,listed_ids=list(R["CHOICES"]),prediction_index=48,
            native_step=47,current_row=32751,scratch_bytes=V["BYTES"],units="pre_argmax_bf16_logits",
            tie="lowest_vocabulary_id",earlier_k32_roots=[self.earlier[k]["sha256"] for k in ("prefill","final")],
            earlier_logits=self.prior["record"]["payload_sha256"],guard="preserve_48_match_free_bf16_through_stop",
            timing_eligible=False,release_qualified=False,eligible_for_unseen=False)

    def collect(self,root,pin):
        self.off,self.shadow = None,False
        return super().collect(root,pin)

    def describe(self,job,row,proc):
        i,m = job["index"],job["mode"]
        check(SCHEDULE[i]==(job["name"],m) and job["group"]=="k32" and
              (i==0 or self.off is not None) and (i!=2 or self.shadow),"mode order")
        state = V["receipt"](row,m)
        ids = row["token_ids"]
        grade = O["grade"](self.tok,ids,self.codes,self.orders["original"])
        check(state["last_callback_ns"]<=proc["elapsed_s"]*1e9 and
              state["stop_index"]==(grade["visible_ids"] if grade["stop"] else None),"callback origin")
        faults,first = V["controls"](vars(self),row,m,self.prior,self.off)
        if not proc["sampled_below_12_gib"]:
            faults.append("sampled_memory")
        if max(state["mlx_prefill_peak_bytes"],row["phys_footprint_peak_bytes"],row["resident_bytes"])>=12<<30:
            faults.append("high_water")
        out = dict(**grade,token_ids=ids,mode=m,state=state,failures=faults,
            peak_bytes=proc["sampled_peak_bytes"],samples=proc["samples"],exit_misses=proc["possible_exit_polls"],
            resident_bytes=row["resident_bytes"],phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],
            power=proc["power"],swapouts=proc["swapouts"],before=proc["before"])
        if faults:
            return out
        if m=="off":
            self.off = dict(row,prompt_ids=None,text=None)
        elif m=="shadow":
            self.shadow = True
        else:
            before = dict(self.anchor_score("k32"),token_ids=self.anchors["k32"])
            out["result"] = V["outcome"](before,grade,ids,state,self.prior,first)
            faults.extend(out["result"]["quality_holds"])
        return out

    def replay(self,root,pin,evidence=None,partial=False):
        _,rows,files,_,_ = self.collect(root,pin)
        sha = digest(encode(files))
        check(evidence is None or sha==evidence,"evidence drift")
        for r in rows:
            r.setdefault("mode",MODES[r["index"]])
        failures = [dict(index=r["index"],codes=r["failures"]) for r in rows if r["failures"]]
        result = rows[-1].get("result") if rows else None
        complete = result is not None and not failures
        check(rows and (partial or complete or failures),"unfinished study")
        status = ("recovery" if complete else "scored_negative" if result is not None
                  else "invalid" if failures else "pending")
        return dict(plan_sha256=pin,evidence_sha256=sha,parents=self.parents,documents=1,questions=1,
            cases=rows,complete=complete,scored=result is not None,status=status,failures=failures,
            pending=list(range(len(rows),3)),original_gate_unchanged=True,assisted=False,
            timing_eligible=False,eligible_for_unseen=False,release_qualified=False)


def invoke(command,*,env,**kwargs):
    options = dict(env)
    mode = options.pop("OS_CHOICE_MARGIN")
    check(mode in MODES and "OS_CURRENT_ROW" not in options and options.get("OS_REQUIRE_POWER")=="1",
          "unexpected environment")
    return subprocess.Popen(command,env=dict(options,OS_CURRENT_ROW=mode),**kwargs)


# Preserve the existing one-use attempt, privacy, wall-clock and memory checks.
proxy = SimpleNamespace(Popen=invoke,DEVNULL=subprocess.DEVNULL,TimeoutExpired=subprocess.TimeoutExpired,
                        SubprocessError=subprocess.SubprocessError)
capture = bind(C["capture"],SCHEDULE=SCHEDULE,subprocess=proxy)
run = bind(O["run"],SCHEDULE=SCHEDULE,proof=proof,g=dict(g,capture=capture),FAILURES=C["CODES"])
main = bind(E["main"],Study=Study,run=run,proof=proof,SCHEDULE=SCHEDULE,__doc__=__doc__)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Rejected current-row study. Check plan, proof, controls and guards.") from None
