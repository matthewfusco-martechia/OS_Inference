"""Isolated K32 native attention-scale diagnostic. Only run can launch one named job."""
from hashlib import sha256
from pathlib import Path
import os
import runpy
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PARENT = "7141a34260fbcb2db0bb17f4943adca47d33282f56f0acc720c1324e6a60950c"
CRITERIA = "7f5e1d91ad7b8574299cc9b2acb6bb656de074966e980620f95d8ef260518e54"
STAGER = "694681eb9b85308f3c6a44648b3f5b30fba1fe139847c6cee7b364711e315fff"
SWIFT = "76227dbc715d347656b2b1bfa8f917f6c7bd65067134c6c908a413e200980c4f"
STAGE = "3348a67f7d3383cc2f6bc8d9b082c47c6970f8be94d85906d4d3341ac3238567"


def source(rel,pin):
    p = HERE.parent/rel
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError("Dependency mismatch")
    return runpy.run_path(str(p))


L = source("ProjectLayerHistory/study.py",PARENT)
C = source("ProjectRecoveryCriteria/criteria.py",CRITERIA)
P = source("ProjectOrderRobustness/stage.py",STAGER)
R,E,O,V,g,N,D,bind,check,read,encode,digest = (L[k] for k in
    ("R","E","O","V","g","N","D","bind","check","read","encode","digest"))
read(HERE/"Scale.swift.in",SWIFT)
CASES = ("sham",D,"original","exchange")
SCHEDULE = [(name,mode) for name in CASES for mode in P["MODES"]]
EXTRA = {"active_kv","native_active_rows","callback_ns","scale_probe"}
inputs = bind(E["inputs"], V={"STAGE":STAGE})
CODES = dict(L["CODES"], **{"scale witness":"witness","scale routing":"route"})
scan = bind(O["Study"].collect,FAILURES=CODES)
PINNED_GAIN = 0x3f91be9c


def proof(paths,old):
    check(len(old["objects"])==len(g["OBJECTS"])==20,"Release object count")
    cli = paths["k32"]
    receipt = L["parse"](read(cli.parent/"stage.json",STAGE))
    check(set(paths)=={"k32"} and receipt["scale_bits"]==list(P["SCALES"])
          and receipt["witness_bytes"]==16384,"stage scope")
    # Reuse the Release object and file inventory checks on this distinct stage.
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK)
          and receipt["profile"]=="order-scale" and receipt["k32_parent"]==L["BASE"]
          and receipt["kv_group_size"]==O["WIDTH"]["k32"] and receipt["modes"]==list(P["MODES"])
          and receipt["prompts"]=={"32704/"+n:h for n,h in R["PROMPTS"].items()},"binary")
    for f,h in (("stage.py",STAGER),("Scale.swift.in",SWIFT)):
        check(receipt["generator"]["ProjectOrderRobustness/"+f]==h,"wrong generator")
        read(HERE/f,h)
    for f,h in receipt["output"].items():
        O["stage"]["read"](cli.parent/f,h)
    check(read(cli.parent/"build-inputs.json")==inputs(old["objects"]),"wrong Release objects")
    return {"k32":digest(cli.read_bytes())}


def commands(mode,ids,blocks):
    # Native step j consumes prediction j. The first prediction came from MLX.
    scale = P["SCALES"][P["MODES"].index(mode)]
    return [[N+j,N+j+1,4294967295,(j+1)%3,scale,PINNED_GAIN,blocks,ids[j],ids[j+1],ids[j+1]]
            for j in range(63)]


def verify(row,name,mode):
    ids,h = row["token_ids"],R["PROMPTS"][name]
    check((name,mode) in SCHEDULE and O["lib"]["valid_ids"](ids,64)
          and R["same"]({k:row[k] for k in V["ROUTE"]},V["ROUTE"])
          and R["same"](row["native_active_rows"],N+63),"scale routing")
    if row["prompt_ids"] is not None:
        check(digest(encode(row["prompt_ids"])[:-1])==h,"prompt digest")
    state = R["kv"]["verify"](row["active_kv"],"k32",h,N)
    mark = row["scale_probe"]
    peak,blocks = mark["mlx_prefill_peak_bytes"],mark["commands"][0][6]
    check(type(peak) is int and 0<peak<=48<<30 and type(blocks) is int and blocks in (64,128,256)
          and R["same"](mark,dict(schema=1,mode=mode,prompt_sha256=h,bytes=16384,
              mlx_prefill_peak_bytes=peak,commands=commands(mode,ids,blocks))),"scale witness")
    stop = next((j for j,t in enumerate(ids) if t in (151643,151645)),None)
    clocks = R["callbacks"](row,stop)
    return dict(**state,**clocks,stop_index=stop,blocks=blocks,scale_bits=mark["commands"][0][4],
                gain_bits=PINNED_GAIN,steps=63,mlx_prefill_peak_bytes=peak,witness_sha256=digest(encode(mark)))


def contrast(ref,row):
    a,b = ref["active_kv"],row["active_kv"]
    before,after = ref["token_ids"],row["token_ids"]
    check(a["prompt_sha256"]==b["prompt_sha256"],"wrong pair")
    changes = [j for j,(x,y) in enumerate(zip(a["final"]["planes"],b["final"]["planes"],strict=True))
               if x!=y]
    holds = []
    if not R["same"](a["prefill"],b["prefill"]):
        holds.append("prefill_changed")
    if before[0]!=after[0]:
        holds.append("first_mlx_prediction_changed")
    if ref["scale_probe"]["commands"][0][6]!=row["scale_probe"]["commands"][0][6]:
        holds.append("partition_changed")
    if before[:63]==after[:63] and any(i<6 for i in changes):
        holds.append("layer_zero_changed_with_identical_feedback")
    if not any(i>=6 for i in changes):
        holds.append("no_deeper_state_contrast")
    return dict(prefill_equal=a["prefill"]==b["prefill"],same_consumed=before[:63]==after[:63],
                changed_final_planes=len(changes),layers=sorted({i//6 for i in changes}),state_holds=holds)


class Study(L["Study"]):
    def __init__(self,tokenizer):
        super().__init__(tokenizer)
        self.attach_controls()
        for n,a in self.anchors.items():
            check(digest(self.data[N,n][0])==a["prompt"] and
                  [self.codes[n][i] for i in self.orders[n]]==list(a["gold"].values()),"input identity")

    def attach_controls(self):
        prior,summary = C["history"]()
        self.public = summary["index_sha256"]
        self.anchors = {n:prior["dictionary" if n==D else n] for n in CASES}
        for n,a in self.anchors.items():
            check(a["prompt"]==R["PROMPTS"][n] and a["ids"]==R["anchor"](n)
                  and (a["state"] is None)==(n==D),"anchor drift")

    def plan(self,binaries):
        plan = super().plan(binaries)
        originals = {job["name"]:job for job in plan["jobs"]}
        jobs = [dict(originals[n],index=i,pair=i//2,mode=m,scale_bits=P["SCALES"][i%2],
                     historic_roots=self.anchors[n]["state"]) for i,(n,m) in enumerate(SCHEDULE)]
        del plan["budgets"],plan["control_64_ids_and_all_planes"]
        return dict(plan,study="order-robustness",jobs=jobs,runner=digest(read(HERE/"study.py")),
                    parent_collector=PARENT,criteria=CRITERIA,public=self.public,stage=STAGE,stager=STAGER,
                    swift=SWIFT,build_inputs=digest(inputs(self.old["objects"])),witness_bytes=16384,
                    gain_bits=PINNED_GAIN,stock_64_ids=True,paired_prefill_planes=240,
                    policy="native_query_scale_only",supplied_history=False,original_gate_unchanged=True,
                    reserve_bytes=2560*48640,first_repair={"sham":42,"original":48},stop_id=151645)

    def collect(self,root,pin):
        self.ref = None
        return scan(self,root,pin)

    def response(self,row,job):
        check(EXTRA<=row.keys(),"scale witness")
        return O["Study"].response(self,{k:v for k,v in row.items() if k not in EXTRA},job)

    def describe(self,job,row,proc):
        n,m = job["name"],job["mode"]
        check((n,m)==SCHEDULE[job["index"]],"wrong job")
        ids,anchor = row["token_ids"],self.anchors[n]
        check(job["prompt_file_sha256"]==anchor["prompt"] and job["anchor_sha256"]==O["stamp"](anchor["ids"])
              and job["historic_roots"]==anchor["state"] and job["pair"]==job["index"]//2,"control link")
        state = verify(row,n,m)
        answer = self.grade(n,ids)
        check(job["scale_bits"]==state["scale_bits"],"registered scale")
        check(state["last_callback_ns"]<=proc["elapsed_s"]*1e9 and
              (state["stop_index"] if answer["stop"] else 64)==answer["visible_ids"],"callback origin")
        issues = []
        diff = [j for j,x in enumerate(ids) if x!=anchor["ids"][j]]
        out = dict(**answer,token_ids=ids,mode=m,failures=issues,state=state,
                   prompt_sha256=anchor["prompt"],anchor_ids_sha256=job["anchor_sha256"],
                   prior_stop_index=anchor["grade"]["visible_ids"],
                   first_difference=diff[0] if diff else None,differing_indices=diff,
                   first_difference_through_stop=next((j for j in diff if j<=min(
                       answer["visible_ids"],anchor["grade"]["visible_ids"])),None),
                   callback_ns=row["callback_ns"],samples=proc["samples"],exit_misses=proc["possible_exit_polls"],
                   peak_bytes=proc["sampled_peak_bytes"],power=proc["power"],before=proc["before"],
                   resident_bytes=row["resident_bytes"],phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],
                   swapouts=proc["swapouts"],ttft_s=row["ttft_s"],elapsed_s=proc["elapsed_s"])
        if not proc["sampled_below_12_gib"] or max(state["mlx_prefill_peak_bytes"],row["resident_bytes"],
                                                   row["phys_footprint_peak_bytes"])>=R["LIMIT"]:
            issues.append("memory")
        if m=="stock":
            self.ref = dict(row,prompt_ids=None,text=None)
            if diff:
                issues.append("control_id_drift")
            if anchor["state"] and [state[k] for k in ("prefill_sha256","final_sha256")]!=anchor["state"]:
                issues.append("control_state_drift")
        else:
            out["comparison"] = contrast(self.ref,row)
            issues.extend(out["comparison"]["state_holds"])
            q = R["quality"](n,self.grade(n,self.ref["token_ids"]),answer,ids)
            cut = R["PREFIX"][n]
            if cut < 56 and diff[:1] != [cut]:
                q["quality_holds"].append("wrong_first_repair")
            out["quality"] = q
            if not issues and q["quality_holds"]:
                out["phase"] = "scored_negative"
            issues.extend(q["quality_holds"])
        if issues:
            out.setdefault("phase","resource_hold" if "memory" in issues else "invalid")
        return out

    def replay(self,root,pin,evidence=None,partial=False):
        _,rows,files,_,_ = self.collect(root,pin)
        stamp = digest(encode(files))
        check(evidence is None or stamp==evidence,"evidence drift")
        for r in rows:
            r.setdefault("mode",SCHEDULE[r["index"]][1])
        failures = [dict(index=r["index"],name=r["name"],mode=r["mode"],codes=r["failures"],
                         phase=r.get("phase","interrupted")) for r in rows if r["failures"]]
        done = len(rows)==8 and not failures
        check(rows and (partial or failures or done),"unfinished")
        pairs = []
        for i in range(0,len(rows),2):
            control = rows[i]
            candidate = rows[i+1] if i+1<len(rows) else None
            pairs.append(dict(name=control["name"],stock_index=i,scaled_index=i+1 if candidate else None,
                        stock_verified=not control["failures"],accepted=bool(candidate and not candidate["failures"]),
                        first_difference=candidate.get("first_difference") if candidate else None,
                        quality=candidate.get("quality") if candidate else None))
        resource = {"memory","resource","power","clock_power","swap","preflight","resident",
                    "load","poll_gap","poll_miss","poll_exit","sample"}
        decision = ("screen_complete" if done else "partial" if not failures else "scored_negative"
                    if failures[0]["phase"]=="scored_negative"
                    else "resource_hold" if resource.intersection(failures[0]["codes"]) else "invalid")
        return dict(plan_sha256=pin,evidence_sha256=stamp,stage=STAGE,complete=done,status=decision,cases=rows,pairs=pairs,
                    order_pin=E["PIN"],order_evidence=E["EVIDENCE"],k32_pin=O["OLD"],k32_evidence=O["EVIDENCE"],
                    first_failure=failures[0] if failures else None,failures=failures,pending=list(range(len(rows),8)),
                    documents_planned=2,questions_planned=4,policy="native_query_scale_only",
                    assisted=False,supplied_history=False,timing_eligible=False,release_qualified=False,
                    eligible_for_unseen=False,original_gate_unchanged=True)


def capture(study,cli,model,job,binary,previous,temp):
    def spawn(command,*,env,**kwargs):
        check(env.pop("OS_LAYER_HISTORY")==job["mode"] and P["KEY"] not in env,"selector")
        return subprocess.Popen(command,env=dict(env,OS_ORDER_SCALE=job["mode"]),**kwargs)
    proxy = SimpleNamespace(Popen=spawn,DEVNULL=subprocess.DEVNULL,SubprocessError=subprocess.SubprocessError,
                            TimeoutExpired=subprocess.TimeoutExpired)
    return bind(L["capture"],subprocess=proxy,SCHEDULE=SCHEDULE)(study,cli,model,job,binary,previous,temp)


run = bind(O["run"],proof=proof,SCHEDULE=SCHEDULE,g=dict(g,capture=capture),FAILURES=CODES)
main = bind(E["main"],__doc__=__doc__,Study=Study,SCHEDULE=SCHEDULE,proof=proof,run=run)
if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Scale study rejected. Check registration, platform and controls.") from None
