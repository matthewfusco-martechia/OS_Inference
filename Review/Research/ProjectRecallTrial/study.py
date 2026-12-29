"""Fresh K16/V64 quality screen. Only run starts a process, one explicitly named index."""
from hashlib import sha256
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPAIR = HERE.parent/"ProjectRecallRepair"
BASE = "7141a34260fbcb2db0bb17f4943adca47d33282f56f0acc720c1324e6a60950c"
REVIEW = "c8330d77d9e66fcba046f27d9c527cc482c73107132c2c68aa3c49e8fc6e70e6"
STAGER = "e66386b60ff2eb14385cec9a2dc87c4d5eeb9c550b336ed6df51852367453985"
SWIFT = "eaa772dbe5f2dde9f66ecd1627017ad6ab303ab5a68e060b2f28d5fc8ae620c4"
ARITH = "45e4b5e63d7a1578a17e29b28a6766c622442139ca66c3be02ae545ba731d799"
source = HERE.parent/"ProjectLayerHistory/study.py"
if source.resolve()!=source or sha256(source.read_bytes()).hexdigest()!=BASE:
    raise ValueError("collector source")
L = runpy.run_path(str(source))
R,E,O,V,g,N,DICT,bind,check,read,encode,digest,parse,write = (L[k] for k in
    ("R","E","O","V","g","N","D","bind","check","read","encode","digest","parse","write"))
read(REPAIR/"Recall.swift.in",SWIFT)
D,P,F = (O["trusted"](REPAIR/name,pin) for name,pin in
         (("decision.py",REVIEW),("stage.py",STAGER),("arithmetic.py",ARITH)))
STAGE,MODES = D["STAGE"],D["MODES"]
SCHEDULE = tuple((DICT if n=="dictionary" else n,m) for n,m in D["SCHEDULE"])
check(MODES==P["MODES"]==F["MODES"] and len(SCHEDULE)==12 and
      [n for n,_ in SCHEDULE[::3]]==["original","exchange","sham",DICT],"scope")
EXTRA = {"native_active_rows","active_kv","callback_ns","recall_probe"}
inputs = bind(E["inputs"],V={"STAGE":STAGE})
CODES = dict(L["CODES"],**{"missing recall fields":"layout","route":"route","coverage":"coverage",
    "operand witness":"operand","request":"prompt","invalid process counter":"counter",
    "power guard":"power","missing or duplicate plane digest":"plane_count",
    "shadow record":"shadow_shape","clock gap":"clocks","visibility clock":"visibility"})
scan = bind(O["Study"].collect,FAILURES=CODES)


def budget(mode):
    """Conservative KV provision. Allocator and instruction lifetimes remain unobserved."""
    check(mode in MODES,"layout")
    width = 32 if mode=="stock" else 16
    m = F["budget"]()
    b = m["layout"][str(width)]
    # Full pitch for two ordinary dense planes and another two for widened K.
    # Price two spare packed layers and the largest expanded code/write scratch.
    dense = 33792*4096*(2 if width==32 else 4)
    temporaries = m["peak_logical_one_tensor"]
    wide = 0 if width==32 else sum(temporaries[k] for k in
                                ("expanded_prompt_input","expanded_write_codes","expanded_history_codes"))
    compact = m["collapsed_plane_bytes"] if mode=="shadow" else 0
    scratch = dense+wide+2*(b["cache_bytes"]//40)+compact+m["witness_bytes"]
    required = b["total_with_reserve"]+scratch
    check(required<=2560<<20,"budget")
    return dict(b,key_group=width,value_group=64,kv_workspace_allowance=scratch,
                required_bytes=required,cap_bytes=2560<<20)


def proof(paths,old):
    """Verify both the stage and the original twenty linked Release objects before and after."""
    check(set(paths)=={"k32"},"binary set")
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"binary")
    receipt = parse(read(cli.parent/"stage.json",STAGE))
    check(receipt["profile"]=="recall-key-groups" and receipt["layout_parent"]==P["PARENT"] and
          receipt["modes"]==list(MODES) and receipt["witness_bytes"]==65536 and
          receipt["prompts"]=={"32704/"+k:v for k,v in R["PROMPTS"].items()},"stage")
    for m in MODES:
        b = budget(m)
        check(receipt["row_bytes"][m]==b["row_bytes"] and
              receipt["kv_group_size"][m]==dict(key=b["key_group"],value=64),"width")
    for k,pin in (("stage.py",STAGER),("Recall.swift.in",SWIFT)):
        check(receipt["generator"]["ProjectRecallRepair/"+k]==pin,"composition")
        read(REPAIR/k,pin)
    for path,pin in receipt["output"].items():
        O["stage"]["read"](cli.parent/path,pin)
    check(read(cli.parent/"build-inputs.json")==inputs(old["objects"]),"linked object identity")
    return {"k32":digest(cli.read_bytes())}


def audit(answer):
    """Retain official slots separately from literal slot and six-digit presence."""
    def fields(key):
        return {k:v[key] for k,v in answer["slots"].items()}
    return dict(fields=fields("official"),raw=fields("raw_slot"),anywhere=fields("anywhere"),
                exact=answer["exact"],correct_stopped=answer["exact"] and answer["stop"] is not None,
                correct_positions=answer["correct_positions"],stop_id=answer["stop"],
                visible_ids=answer["visible_ids"],format=answer["format_ok"])


# Preserve sanitized, structurally valid receipts on a measured adverse result.
# Malformed output takes the collector's fixed-code path and is never exported.
HOLDS = {"changed control IDs":"anchor_drift","control state":"control_state",
         "shadow planes":"shadow_planes","changed shadow read":"shadow_read",
         "arithmetic drift":"arithmetic_drift","missing key contrast":"no_contrast",
         "changed layer-zero V":"value_drift","missing operand contrast":"no_operand_contrast",
         "non-numeric answer needs original scorer":"grammar_unverified",
         "unobserved visible vocabulary":"grammar_unverified","score mismatch":"score_disagreement"}
RESOURCE = {"memory","resource","power","clock_power","swap","preflight","resident",
            "load","poll_gap","poll_miss","poll_exit","sample"}


class Study(L["Study"]):
    def __init__(self,tokenizer):
        # The parent independently reconstructs each input and scores the sealed
        # order-01 and K32-02 responses using the fixed tokenizer and dictionary.
        super().__init__(tokenizer)
        self.attach()
        for (n,k),(raw,*_) in self.data.items():
            check(n==N and digest(raw)==R["PROMPTS"][k],"input")

    def attach(self):
        self.refs,_ = D["history"]()
        check(set(self.data)=={(N,k) for k in R["PROMPTS"]},"allowlist")
        for i in range(0,len(SCHEDULE),3):
            n,k = D["SCHEDULE"][i][0],SCHEDULE[i][0]
            a = self.refs[n]
            check(a["prompt"]==R["PROMPTS"][k] and R["anchor"](k)==a["ids"] and
                  (a["state"] is None)==(k==DICT) and
                  list(a["gold"].values())==[self.codes[k][j] for j in self.orders[k]] and
                  D["same"](audit(self.grade(k,a["ids"])),a["grade"]),"anchor mismatch")

    def plan(self,binaries):
        # The job group is the inherited binary slot. key_group and mode fix its arithmetic.
        base = super().plan(binaries)
        source_jobs = {j["name"]:j for j in base["jobs"]}
        budgets = {m:budget(m) for m in MODES}
        jobs = []
        for i,(name,mode) in enumerate(SCHEDULE):
            a = self.refs[D["SCHEDULE"][i][0]]
            jobs.append(dict(source_jobs[name],index=i,mode=mode,key_group=budgets[mode]["key_group"],
                             allocated=budgets[mode]["cache_bytes"],historical_roots=a["state"]))
        return dict(base,study="recall-k16",runner=digest(read(HERE/"study.py")),study_base=BASE,
                    review=REVIEW,arithmetic=ARITH,stager=STAGER,swift=SWIFT,stage=STAGE,
                    layout_parent=P["PARENT"],index_pins=dict(D["C"]["INDEX"],**{"k32-02":O["INDEX"]}),
                    build_inputs=digest(inputs(self.old["objects"])),jobs=jobs,budgets=budgets,
                    required_stop_id=151645,required_first_difference=D["CUT"],order_indices=list(range(9)),
                    exact_answer_gate_modes=["split"],historical_roots_required=["original","exchange","sham"],
                    dictionary_indices=[9,10,11],supplied_history=False,single_process_per_index=True)

    def collect(self,root,pin):
        self.normalized = []
        self.binary = parse(read(root/"plan.json",pin))["registered_cli"]["k32"]
        return scan(self,root,pin)

    def response(self,row,job):
        check(EXTRA<=row.keys(),"missing recall fields")
        return g["Study"].response(self,{k:v for k,v in row.items() if k not in EXTRA},
                                    dict(job,group=dict(key=job["key_group"],value=64)))

    def validate(self,raw,trace,job,binary,previous,end):
        row,proc,end = super().validate(raw,trace,job,binary,previous,end)
        stamps = [0]+[x["seconds"] for x in trace["samples"]]+trace["missed"]+[proc["elapsed_s"]]
        gaps = [b-a for a,b in zip(stamps,stamps[1:])]
        check(min(gaps)>=0 and proc["swapouts"]==0,"clock gap")
        return row,dict(proc,max_gap_ns=round(max(gaps)*1e9)),end

    def describe(self,job,row,proc):
        i = job["index"]
        case,mode = D["SCHEDULE"][i]
        check((job["name"],job["mode"])==SCHEDULE[i] and len(self.normalized)==i,"sequence")
        anchor = self.refs[case]
        ids = row["token_ids"]
        answer = self.grade(job["name"],ids)
        original = audit(answer)
        clocks = R["callbacks"](row,answer["visible_ids"] if answer["stop"] is not None else None)
        elapsed = round(proc["elapsed_s"]*1e9)
        check(clocks["last_callback_ns"]<=elapsed,"callback origin")
        probe = row["recall_probe"]
        canonical = probe["canonical_k32"]
        if mode=="shadow":
            D["K"]["verify"](canonical,"k32",anchor["prompt"],N)
        else:
            check(canonical is None,"shadow record")
        receipt = dict(index=i,name=case,mode=mode,stage=STAGE,prompt_sha256=job["prompt_file_sha256"],
                       binary=self.binary,assisted=False,supplied_history=False,foreign_markers=[],
                       authenticated=True,failures=[],elapsed_ns=elapsed,original_audit=original,
                       result=dict(row,prompt_ids=None,text=None),power=proc["power"],swapouts=proc["swapouts"],
                       unconfirmed_misses=proc["missed_polls"]-proc["possible_exit_polls"],
                       sampled_peak_bytes=proc["sampled_peak_bytes"],max_gap_ns=proc["max_gap_ns"],
                       samples=proc["samples"])
        self.normalized.append(receipt)
        failures = []
        phase = None
        quality = None
        try:
            quality = D["verify"](receipt,anchor,i,self.normalized)
        except ValueError as exc:
            if str(exc)=="resource hold":
                check(type(probe["mlx_prefill_peak_bytes"]) is int and probe["mlx_prefill_peak_bytes"]>0
                      and max(proc["sampled_peak_bytes"],row["phys_footprint_peak_bytes"],
                              row["resident_bytes"],probe["mlx_prefill_peak_bytes"])>=R["LIMIT"],"invalid peak")
                failures.append("memory")
                phase = "resource"
            elif str(exc) in HOLDS:
                failures.append(HOLDS[str(exc)])
                phase = "verify"
            else:
                raise
        if quality and quality["holds"]:
            failures.extend(quality["holds"])
            phase = "scored"
        active = row["active_kv"]
        roots = [active[k]["sha256"] for k in ("prefill","final")]
        deltas = [j for j in range(64) if ids[j]!=anchor["ids"][j]]
        changes = {}
        for key in ("fields","raw","anywhere"):
            a,b = anchor["grade"][key],original[key]
            changes[key] = dict(gained=[k for k in a if b[k] and not a[k]],
                                lost=[k for k in a if a[k] and not b[k]])
        state = dict(key_group=job["key_group"],cache_bytes=row["kv_allocated_bytes"],
                     prefill_sha256=roots[0],final_sha256=roots[1],prefix_verified=True,
                     historical_state_match=(roots==anchor["state"] if mode=="stock" and
                                             anchor["state"] is not None else None),
                     canonical_match=(D["same"](canonical,self.normalized[i-1]["result"]["active_kv"])
                                      if mode=="shadow" else None),
                     operand_samples={k:probe[k] for k in D["PROOFS"]},prefill_order=probe["prefill_order"])
        common = min(original["visible_ids"],anchor["grade"]["visible_ids"])
        return dict(answer,mode=mode,case=case,failures=failures,phase=phase,quality=quality,changes=changes,
                    token_ids=ids,prompt_sha256=anchor["prompt"],state=state,anchor_positions=anchor["grade"]["correct_positions"],
                    first_difference_through_stop=deltas[0] if deltas and deltas[0]<=common else None,
                    differences_vs_anchor=deltas,first_difference=deltas[0] if deltas else None,
                    callback_ns=row["callback_ns"],**clocks,elapsed_s=proc["elapsed_s"],before=proc["before"],
                    resident_bytes=row["resident_bytes"],phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],
                    mlx_prefill_peak_bytes=probe["mlx_prefill_peak_bytes"],peak_bytes=proc["sampled_peak_bytes"],
                    power=proc["power"],swapouts=proc["swapouts"],samples=proc["samples"],
                    exit_misses=proc["possible_exit_polls"],max_gap_ns=proc["max_gap_ns"],
                    ttft_s=row["ttft_s"],first_text_s=row["first_text_s"])

    def replay(self,root,pin,evidence=None,partial=False):
        _,rows,files,_,_ = self.collect(root,pin)
        stamp = digest(encode(files))
        check(evidence is None or evidence==stamp,"evidence drift")
        for r in rows:
            case,mode = D["SCHEDULE"][r["index"]]
            r.update(arm=mode,mode=mode,case=case,key_group=32 if mode=="stock" else 16)
        first = next((dict(index=r["index"],case=r["case"],mode=r["mode"],codes=r["failures"],
                           phase=r.get("phase","interrupted")) for r in rows if r["failures"]),None)
        complete = len(rows)==len(SCHEDULE) and first is None
        check(partial or complete or first,"unfinished")
        triplets = []
        for j in range(0,len(rows),3):
            part = rows[j:j+3]
            passed = len(part)==3 and all(not r["failures"] for r in part)
            triplets.append(dict(case=part[0]["case"],indices=[r["index"] for r in part],
                                 controls_match=len(part)>=2 and all(not r["failures"] for r in part[:2]),
                                 accepted=passed,quality=part[2].get("quality") if len(part)==3 else None))
        status = ("all_seen_checks" if complete else "pending" if not first else
                  "scored_negative" if first["phase"]=="scored" else
                  "resource_hold" if RESOURCE.intersection(first["codes"]) else "hold")
        return dict(plan_sha256=pin,evidence_sha256=stamp,stage=STAGE,binary=self.binary,
                    parent_pin=E["PIN"],parent_evidence=E["EVIDENCE"],k32_pin=O["OLD"],k32_evidence=O["EVIDENCE"],
                    status=status,complete=complete,cases=rows,triplets=triplets,first_failure=first,
                    failures=[first] if first else [],pending=list(range(len(rows),len(SCHEDULE))),
                    orders_passed=len(triplets)>=3 and all(p["accepted"] for p in triplets[:3]),
                    dictionary_passed=complete,documents_planned=2,questions_planned=4,assisted=False,
                    supplied_history=False,original_gate_unchanged=True,release_qualified=False,
                    eligible_for_unseen=False,timing_eligible=False)


def capture(study,cli,model,job,binary,previous,temp):
    """Reuse the pinned supervisor and exchange its one child selector."""
    mode = job["mode"]
    def invoke(command,*,env,**kwargs):
        check(env.pop("OS_LAYER_HISTORY")==mode and "OS_RECALL_KEYS" not in env and
              "OS_ORDER_SCALE" not in env and env["OS_REQUIRE_POWER"]=="1","selector")
        return subprocess.Popen(command,env=dict(env,OS_RECALL_KEYS=mode),**kwargs)
    proxy = SimpleNamespace(Popen=invoke,DEVNULL=subprocess.DEVNULL,SubprocessError=subprocess.SubprocessError,
                            TimeoutExpired=subprocess.TimeoutExpired)
    return bind(L["capture"],subprocess=proxy,SCHEDULE=SCHEDULE)(study,cli,model,job,binary,previous,temp)


execute = bind(O["run"],SCHEDULE=SCHEDULE,proof=proof,g=dict(g,capture=capture),FAILURES=CODES)


def run(study,root,pin,index,paths,model):
    check(os.getenv("OS_REQUIRE_POWER")=="1","power guard")
    return execute(study,root,pin,index,paths,model)


main = bind(E["main"],__doc__=__doc__,Study=Study,SCHEDULE=SCHEDULE,proof=proof,run=run)
if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Recall trial rejected. Check the source, registration, order and platform.") from None
