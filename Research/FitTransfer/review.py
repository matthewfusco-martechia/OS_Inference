"""Offline replay of sanitized transfer records. No collection, device or build API."""
import json
from hashlib import sha256
from pathlib import Path
import re
import runpy

HERE=Path(__file__).resolve().parent
GEN=HERE/"stage.py"
PUBLIC_STAGE="624dcb3310d463ec522ef4bbfd2d99c6d740aebe5cc613cc7b0c10e2e0c3b401"
if GEN.resolve(strict=True)!=GEN or sha256(GEN.read_bytes()).hexdigest()!=PUBLIC_STAGE:
    raise ValueError("changed transfer stager")
G=runpy.run_path(str(GEN))
STAGER=G["ORIGINAL_STAGER"]
S,F,P,N,MODES,SCHEDULE,ADDED,NAMES,LF,need,pin,encode,digest=(G[k] for k in (
    "S","F","P","N","MODES","SCHEDULE","ADDED","NAMES","LF","need","pin","encode","digest"))
O,A,L,C,g=(S[k] for k in ("O","A","L","C","g"))
lib=O["lib"]
same=F["same"]
valid=P["stamp"]
CAP=2560<<20
LIMIT=12<<30
NO_CREDIT=dict(launch_allowed=False,natural_process=False,timing_eligible=False,
               eligible_for_unseen=False,release_qualified=False,service_qualified=False)
PARENT_PIN="3705ead46f1c07780fe3599233f044055b3c35bf343f273ffd85d06f80f0c100"
PARENT_EVIDENCE="de3955ca7be3aa860f3e4dc796cc0adfee4e3dc93b13ef97ac860442c17ef7b3"
PANEL=("sham","held_out_dictionary","original","exchange")
SHORT="05cc02989f4260066170adb39bb6a392f93e4ca114257f19cb8d2f5f3baddb77"
SHORT_IDS="8e5c39ca4ae56e6b1247a1e20fb082f44798c9cf95e15ff19b25cfdf92027082"
MARKS=("order","outcomes","proposals","selected","checked_prefill","checked_decode",
       "changed_history","changed_decode","guards","witness_bytes","predictions_sha256",
       "metal_high","active_bytes","prompt_rows","final_rows","prior_ids_sha256","differences_vs_anchor",
       "prefill_sha256","final_sha256","stop_index","stop_id")
FIELDS=("early","middle","late","private")


def _historical():
    old,doc,raw=F["package"]("k32-02")
    anchor=F["controls"]()
    need(len(anchor)==10 and set(anchor)==set(PANEL+ADDED) and set(ADDED).isdisjoint(PANEL)
         and len({v["prompt"] for v in anchor.values()})==10,"dedup")
    job,=[j for j in old["jobs"] if j["n"]==8192 and j["group"]=="k32"]
    result=raw("01.result.json")
    small,=[p["candidate"] for p in doc["pairs"] if p["n"]==8192]
    ids=result["token_ids"]
    need(job["index"]==1 and job["name"]=="baseline" and job["prompt_file_sha256"]==SHORT and
         result["kv_allocated_bytes"]==9728*48640 and F["stamp"](ids)==small["predictions_sha256"]==SHORT_IDS
         and small["exact"] is True and small["correct_positions"]==4 and not small["foreign_markers"]
         and ids[:28]==F["canonical"]([small["expected"][k] for k in FIELDS]),"8K prior")
    short=dict(length=8192,question="baseline",prompt_sha256=SHORT,predictions_sha256=SHORT_IDS,
               prior=4,fields=4,stop_index=27,stop_id=151645,fit_attempts=0,fit_result=None)
    wanted={"baseline":3,"agent_b":4,"held_out_dictionary":6,"held_out_logbook":9,
            "archive_dictionary":11,"original":12,"agent_a":14,"chat":17}
    k32={F["ALIAS"].get(j["name"],j["name"]):j for j in old["jobs"] if j["n"]==N and j["group"]=="k32"}
    need({n:j["index"] for n,j in k32.items()}==wanted,"wrong K32 bank")
    cases=lib["cases"]()
    for name,a in anchor.items():
        if name in k32:
            job=k32[name]
            need(job["prompt_file_sha256"]==a["prompt"]==lib["stimulus"](cases[job["name"]]),"question")
        if name in LF:
            c=cases[name]
            need(c["size"]==c["length"]==N and c["field_names"]==list(FIELDS)
                 and c["expected"]==a["target"] and c["session"]==("owner" if name=="baseline" else name),
                 "project identity")
        need((a["kv"] is None)==(name in ("chat","held_out_logbook")) and
             len(a["target"])==(4 if name in LF else 8) and (a["grade"]["strict"] or
             name in ("original","sham")),"scope")
        if a["kv"] is not None:
            F["V"]["verify"](a["kv"],"k32",a["prompt"],N)
    return old,anchor,short,cases


def _accept(plan,doc,approval):
    expected=approval["parent_pin"],approval["parent_evidence"]
    need(pin(plan)==expected[0] and doc["complete"] is True and doc["verdict"]=="complete"
         and doc["strict_gate"]["status"]=="complete" and not doc["failures"] and not doc["pending"]
         and doc["supplied_history"] is False and doc["original_gate_unchanged"] is True,"fit parent stopped")
    result=P["validate"]("fit-trial",doc,*expected,False)
    need(result==dict(status="complete",attempted=12,planned=12,skipped=0),"fit parent")
    old,anchor,short,cases=_historical()
    P["expect"](plan,stage=S["STAGE"],study="fit-trial",runner=G["AUTH"]["ProjectFitTrial/study.py"],
                stager=S["STAGER"],swift=S["SWIFT"],review=S["REVIEW"],operand=doc["operand"],
                checkpoint=old["checkpoint"],inputs=old["inputs"],host=old["host"],objects=old["objects"],
                k32_pin=O["OLD"],k32_evidence=O["EVIDENCE"],assisted=False,supplied_history=False,
                build_inputs=digest(S["inputs"](old["objects"])),halt_on_first_failure=True)
    need(len(plan["jobs"])==12 and len(plan["objects"])==20 and len(plan["inputs"])==10 and
         valid(plan["registered_cli"]["k32"]),"fit plan")
    for i,(j,r) in enumerate(zip(plan["jobs"],doc["cases"],strict=True)):
        name=PANEL[i//3]
        a=anchor[name]
        P["expect"](j,index=i,n=N,name=r["name"],group="k32",mode=MODES[i%3],
                    prompt_file_sha256=a["prompt"],anchor_sha256=O["stamp"](a["ids"]),
                    allocated=33792*48640)
        if i%3<2:
            need(r["token_ids"]==a["ids"] and all(r["state"][k+"_sha256"]==a["kv"][k]["sha256"]
                 for k in ("prefill","final")),"prior control drift")
        else:
            first=r["state"]["first_difference"]
            need(r["token_ids"][:56]==F["canonical"](a["target"]) and
                 first==(42,None,48,60)[i//3] and r["correct_positions"]==8,
                 "noncanonical parent")
    return dict(old=old,anchor=anchor,short=short,cases=cases,operand=doc["operand"],
                panel=doc["cases"],prior_binary=plan["registered_cli"]["k32"],
                registration=dict(approval,report=pin(doc),source=S["STAGE"]))


def registration(ctx,stage,binary):
    old=ctx["old"]
    need(stage==G["STAGE"] and valid(binary) and stage!=S["STAGE"] and
         binary not in {stage,ctx["prior_binary"],ctx["operand"]["binary"],*old["registered_cli"].values()},
         "new source and executable")
    jobs=[]
    for i,(name,mode) in enumerate(SCHEDULE):
        a=ctx["anchor"][name]
        roots=[a["kv"][k]["sha256"] for k in ("prefill","final")] if a["kv"] else None
        jobs.append(dict(index=i,n=N,group="k32",name=name,mode=mode,
            allocated=33792*48640,command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
            prompt_file_sha256=a["prompt"],trailing_lf=name in LF,anchor_sha256=O["stamp"](a["ids"]),
            state_roots=roots,stop_index=a["grade"]["visible"],fields=len(a["target"]),
            denominator=int(i>=3 and mode=="fit"),sentinel=pin(ctx["panel"][i]) if i<3 else None,
            flags=dict(OS_FIT_MODE=mode,OS_FIT_PREFILL=ctx["operand"]["prefill_order"],
                       OS_FIT_TRANSFER="retention-01")))
    obj=dict(zip(g["OBJECTS"],old["objects"],strict=True))
    return dict(schema=1,study=G["PROFILE"],runner=G["ORIGINAL_RUNNER"],stager=STAGER,
        parent=ctx["registration"],operand=ctx["operand"],stage=stage,inputs=old["inputs"],host=old["host"],
        checkpoint=old["checkpoint"],registered_cli={"k32":binary},objects=old["objects"],
        build_inputs=pin(dict(stage=stage,objects=obj)),prior=F["INDEX"],jobs=jobs,short=ctx["short"],
        prompt_rows=N,forced=64,pitch=33792,cursor=N+63,strict_stop=151645,assisted=False,
        supplied_history=False,halt_on_first_failure=True,max_gap_s=1.5,timeout_s=360,
        max_gpu_pct=15,min_cpu_idle_pct=65,cap_bytes=CAP,process_limit=LIMIT,
        modeled=C["budget"](),shadow_and_fit_dispatches=640,witness_bytes=32768,
        explicit_peak_bound=C["budget"]()["with_chat_reserve"]+(8<<20)+32768,
        all_transient_backing_measured=False,
        source_guarded_scratch_max=8<<20,**NO_CREDIT)


def _input(key,raw,expected):
    need(key in NAMES and type(raw) is bytes and len(raw)<=1<<20 and digest(raw)==expected,
         "input identity")
    ids=lib["parse"](raw)
    need(lib["valid_ids"](ids,N) and raw==(encode(ids) if key in LF else encode(ids)[:-1]),"input length")
    return raw


def _answer(ctx,tok,name,ids):
    """Original evaluator plus independent literal and privacy checks."""
    a=ctx["anchor"][name]
    stop=next((i for i,t in enumerate(ids) if t in (151643,151645)),64)
    visible=tok.decode(ids[:stop],skip_special_tokens=True).strip()
    texts=[visible]+[tok.decode(ids,skip_special_tokens=flag) for flag in (True,False)]
    case=ctx["cases"].get(name,{})
    foreign=any(marker in txt for owner,marker in lib["work"]["SECRETS"].items()
                if owner!=case.get("session") for txt in texts)
    if name=="sham":
        # Same frozen positional evaluator. The list-order wrapper rejects a
        # foreign marker early, so keep that adverse finding independently.
        codes=[a["codebook"][k] for k in O["prior"]["NAMES"]]
        seq=[codes.index(t) for t in a["target"]]
        need([codes[j] for j in seq]==a["target"],"sham order")
        s=O["prior"]["score"](tok,ids,records=(codes,seq))
        correct=s["correct_positions"]
        exact=s["exact_answer"]
        need(s["answer_tokens"]==stop and s["answer"]==visible,"order scorer")
        if not foreign:
            official=O["grade"](tok,ids,codes,seq)
            need(official["exact"] is exact and official["correct_positions"]==correct,"original")
    else:
        s,_,text=lib["evaluate"](tok,name,case,ids)
        need(text==visible and s["visible_ids"]==stop and s["predictions_sha256"]==O["stamp"](ids),"scorer")
        correct,exact=s["correct_positions"],s["exact"]
    target=a["target"]
    runs=re.findall(r"\d+",visible)
    six=[x for x in runs if len(x)==6]
    match=lambda words:[words[i:i+1]==[v] for i,v in enumerate(target)]
    pos,raw,anywhere=match(six),match(runs),[v in six for v in target]
    need(sum(pos)==correct and exact is (visible.split()==target),"extraction drift")
    if name!="sham":
        labels=case["field_names"] if name in LF else case["request_order"]
        need(same(s["fields"],dict(zip(labels,pos,strict=True))),"field identity")
    stop_id=None if stop==64 else ids[stop]
    canonical=F["canonical"](target)
    equal=ids[:len(canonical)]==canonical
    valid_text=all(t==220 or 15<=t<=24 for t in ids[:stop])
    if valid_text:
        x=F["grade"](ids,target)
        need(same([pos,raw,anywhere,stop_id,exact],
                  [x["position"],x["raw"],x["present"],x["stop"],x["exact"]]),"independent scorer")
    return dict(positions=pos,raw_slots=raw,anywhere=anywhere,correct=correct,exact=exact,
                foreign=foreign,canonical=equal,stop_index=stop if stop<64 else None,
                stop_id=stop_id,strict_stopped=exact and stop_id is not None,
                private_correct=raw[-1] if name in LF else None,plain_tokens=valid_text)


def _record(ctx,tok,job,row,proc,off):
    i,name,mode=(job[k] for k in ("index","name","mode"))
    need(type(i) is int and 0<=i<21 and (name,mode)==SCHEDULE[i] and job["n"]==N,"job")
    a=ctx["anchor"][name]
    prompts={k:ctx["anchor"][k]["prompt"] for k in NAMES}
    marker=S["bind"](A["marker"],PROMPTS=prompts,SCHEDULE=SCHEDULE)
    verify=S["bind"](A["verify"],PROMPTS=prompts,marker=marker)
    # The raw parent validator has already checked the exact prompt and
    # reconstructed stdout. The serialized active-state key includes its LF.
    need(row["prompt_ids"] is None and row["text"] is None,"redaction")
    st=verify(row,name,mode,ctx["operand"]["prefill_order"],a)
    ids=row["token_ids"]
    answer=_answer(ctx,tok,name,ids)
    need(st["stop_index"]==answer["stop_index"] and st["last_callback_ns"]<=1e9*proc["elapsed_s"],
         "stop clock")
    problems=[]
    if answer["foreign"]:
        problems.append("foreign_marker")
    L["idle"](proc["before"])
    if (min(proc["before"]["cpu_idle_pct"])<65 or proc["power"]!="AC Power" or proc["swapouts"]!=0 or
        C["budget"]()["with_chat_reserve"]+st["metal_high"]+st["witness_bytes"]>CAP or
        not 2<=proc["samples"] or not 0<proc["max_gap_ns"]<=1500000000 or
        proc["missed_polls"]!=proc["possible_exit_polls"] or proc["missed_polls"] not in (0,1)):
        problems.append("resource")
    peaks=[proc["sampled_peak_bytes"],st["mlx_peak_bytes"],row["resident_bytes"],row["phys_footprint_peak_bytes"]]
    if not all(type(x) is int and 0<x<LIMIT for x in peaks):
        problems.append("memory")
    if mode!="fit":
        if ids!=a["ids"]:
            problems.append("stock_64_drift")
        if a["kv"] is not None and not same(row["active_kv"],a["kv"]):
            problems.append("prior_cache_drift")
    comparison=None
    if mode!="off":
        comparison=A["compare"](off,row,mode)
        problems.extend(comparison["state_holds"])
        if mode=="shadow" and not comparison["same_64_ids"]:
            problems.append("shadow_ids")
    if not i//3:
        prior=ctx["panel"][i]
        if ids!=prior["token_ids"] or not all(same(st[k],prior["state"][k]) for k in MARKS):
            problems.append("bridge_drift")
    expected=a["grade"]
    lost={label:[k+1 for k,(before,after) in enumerate(zip(expected[old],answer[new],strict=True))
                 if before and not after] for label,old,new in (
        ("position","position","positions"),("literal","raw","raw_slots"),("presence","present","anywhere"))}
    if mode=="fit":
        if any(lost.values()):
            problems.append("lost_field")
        if not (answer["canonical"] and answer["strict_stopped"] and answer["plain_tokens"] and
                answer["stop_id"]==151645 and answer["stop_index"]==7*len(a["target"])-1):
            problems.append("wrong_answer_or_stop")
    before=expected["visible"]
    end=answer["stop_index"] if answer["stop_index"] is not None else 64
    diffs=st["differences_vs_anchor"]
    return dict(mode=mode,failures=problems,answer=answer,losses=lost,
        prior_full_state=a["kv"] is not None,state=st,comparison=comparison,
        same_through_stop=ids[:before+1]==a["ids"][:before+1],
        first_through_stop=next((j for j in diffs if j<=min(before,end)),None),
        forced_tail_differences=[j for j in diffs if j>max(before,end)],
        visible_fields=len(a["target"]),peaks=peaks,samples=proc["samples"],
        terminal_misses=proc["possible_exit_polls"],max_gap_ns=proc["max_gap_ns"],
        observed_scratch=st["metal_high"],dispatches_inferred=st["guards"]//7)


def classify(row):
    codes=set(row["failures"])
    if "foreign_marker" in codes or "privacy" in codes:
        return "privacy_hold"
    if codes & S["RESOURCE"]:
        return "resource_hold"
    if codes and codes<={"lost_field","wrong_answer_or_stop"}:
        return "scored_negative"
    return "implementation_failure"


class Review:
    """Offline consumer of the inherited, sanitized attempt/result/trace chain only."""
    def __init__(self,ctx,stage,binary,tok,load_prompt):
        self.ctx,self.tok,self.lib,self.load=ctx,tok,lib,load_prompt
        self.expected=registration(ctx,stage,binary)
        self.after=0
        self.data={}

    def plan(self,binaries):
        need(same(binaries,self.expected["registered_cli"]),"CLI drift")
        return self.expected

    def response(self,row,job):
        need(A["EXTRA"]<=row.keys(),"missing fit proof")
        return g["Study"].response(self,{k:v for k,v in row.items() if k not in A["EXTRA"]},
                                   dict(job,group=O["WIDTH"][job["group"]]))

    def _request(self,job):
        i=job["index"]
        need(type(i) is int and 0<=i<21 and same(job,self.expected["jobs"][i]) and
             job["name"] in NAMES and job["n"]==N,"unapproved request")
        return _input(job["name"],self.load(job["name"]),job["prompt_file_sha256"])

    def validate(self,raw,trace,job,binary,previous,end):
        before=trace["before"]
        L["idle"](before)
        cut={k:v for k,v in trace.items() if k!="before"}
        self.data={(N,job["name"]):(self._request(job),None,None,None)}
        try:
            row,proc,ended=g["Study"].validate(self,raw,cut,job,binary,previous,end)
        finally:
            self.data.clear()
        marks=[0]+[x["seconds"] for x in trace["samples"]]+trace["missed"]+[proc["elapsed_s"]]
        gaps=[round(1e9*(b-a)) for a,b in zip(marks,marks[1:])]
        need(min(gaps)>=0 and 0<max(gaps)<=1500000000,"observation gap")
        return dict(row,prompt_ids=None,text=None),dict(proc,before=before,max_gap_ns=max(gaps)),ended

    def describe(self,job,row,proc):
        if job["mode"]=="off":
            self.off=row
        return _record(self.ctx,self.tok,job,row,proc,self.off)

    def replay(self,root,plan_pin,evidence,*,partial=False):
        need(pin(self.expected)==plan_pin and valid(evidence),"external pins")
        _,rows,files,_,_=S["scan"](self,root,plan_pin)
        need(pin(files)==evidence and (bool(rows) or partial) and len(rows)<=21,"receipt integrity")
        failure=next((r for r in rows if r["failures"]),None)
        complete=len(rows)==21 and failure is None
        need(complete or failure or partial,"partial cannot be sealed")
        added=[r for r in rows if r["index"]>=3 and r.get("mode")=="fit"]
        retained=[r for r in added if not r["failures"]]
        base=[a["grade"] for a in self.ctx["anchor"].values()]
        initial=dict(correct_positions=sum(sum(x["position"]) for x in base),
                     positions=sum(len(x["position"]) for x in base),
                     exact_stopped=sum(x["strict"] for x in base),questions=len(base))
        need(list(initial.values())==[61,64,8,10],"original panel")
        passed=self.ctx["panel"][2::3]
        final=dict(strict_stopped=sum(x["exact"] and x["stop"]==151645 for x in passed)+
                                  sum(r["answer"]["strict_stopped"] for r in retained),
                   correct_positions=sum(x["correct_positions"] for x in passed)+
                                     sum(r["answer"]["correct"] for r in retained),fields=initial["positions"])
        need(not complete or list(final.values())==[10,64,64],"whole-panel mismatch")
        return dict(plan=plan_pin,evidence=evidence,complete=complete,
            verdict="review_only" if complete else classify(failure) if failure else "pending",
            first_failure=None if not failure else dict(index=failure["index"],codes=failure["failures"]),
            pending=list(range(len(rows),21)),spent=len(rows),cases=rows,
            parent_fit_deltas=[x["state"]["differences_vs_anchor"] for x in passed],
            parent_exit_misses=[x["index"] for x in self.ctx["panel"] if x["exit_misses"]],
            prior_8k=self.ctx["short"],distinct_32k_questions=10,parent_fit_questions=4,
            previous_32k=initial,
            new_questions_attempted=sum(r["index"]>=3 and r["index"]%3==2 for r in rows),
            retained_questions=len(retained),retained_fields=sum(r["visible_fields"] for r in retained),
            full_panel_if_complete=final if complete else None,
            sentinel_denominator=0,**NO_CREDIT)


# Exact old job metadata. The second logbook was previously run at K32-02 index 09.
STATIONS={"archive_dictionary":(0,523649717,"dictionary"),
          "held_out_logbook":(6,731938597,"logbook")}
PROJECT=("baseline","agent_a","agent_b","chat")
PREFIX=30660


def _reader(x,ctx,primary,bind):
    """Only the previously verified tokenizer in the same process can regenerate these bytes."""
    need,same=x["need"],x["same"]
    work,prior=x["lib"]["work"],x["O"]["prior"]
    names=set(PROJECT)|set(STATIONS)|{"sham"}
    need(names==set(x["NAMES"]) and set(x["LF"])==set(PROJECT) and N==x["N"] and
         work["PUBLIC"][N]==PREFIX and len({ctx["anchor"][k]["prompt"] for k in names})==7,"provider scope")
    cached={}
    common_prefix=[]
    def project(key,case):
        path=f"{N}/{key}.json"
        need(case["path"]==path and case["name"]==key and case["length"]==case["size"]==N and
             case["project_tokens"]==PREFIX and case["session"]==("owner" if key=="baseline" else key) and
             case["sha256"]==ctx["anchor"][key]["prompt"],"project registration")
        # Generate just this case. The original common() call populates manifest
        # fields only. Compare to the first authenticated public slice in this
        # replay. Full-file pins independently protect that first slice.
        def common(row,baseline):
            need(len(row)==N and (baseline==row if key=="baseline" else not baseline),"baseline role")
            if not common_prefix:
                common_prefix.extend(row[:PREFIX])
            need(work["common"](row,common_prefix)==PREFIX,"public slice")
            return work["common"](row,baseline) if key=="baseline" else PREFIX
        gen=bind(work["generate"],SIZES=(N,),CASES=(key,),common=common)
        manifest,files=gen(primary.tok)
        need(same(manifest["cases"],[case]) and set(files)=={path},"project generation")
        return files[path]

    def station(key,case):
        index,seed,doc=STATIONS[key]
        need(case["arm"]=="original" and case["index"]==index and case["seed"]==seed and
             case["document"]==doc and case["split"]+"_"+doc==key and
             case["prompt_sha256"]==ctx["anchor"][key]["prompt"],"station registration")
        _,order=prior["records_for_seed"](seed)
        need([prior["NAMES"][j] for j in order]==case["request_order"],"station order")
        ids,starts=prior["prompt"](primary.tok,N,seed,document=doc)
        need(same(starts,case["record_starts"]) and len(starts)==8,"station offsets")
        return x["encode"](ids)[:-1]

    def load(name):
        need(type(name) is str and name in names,"unknown request")
        if name not in cached:
            if name=="sham":
                raw=primary.data[N,name][0]
            elif name in STATIONS:
                raw=station(name,ctx["cases"][name])
            else:
                raw=project(name,ctx["cases"][name])
            cached[name]=x["_input"](name,raw,ctx["anchor"][name]["prompt"])
        return cached[name]
    return load

BANK=F["PUBLIC"]
FIT="fit-trial-01"
OPERAND="fit-operand-02"
PARENTS={FIT:dict(index="e9381e8d585774d70da6b5b6df7c48a3d0be321fa2ec4455b8fb2ca6d05e30ef",
                  pin=PARENT_PIN,evidence=PARENT_EVIDENCE),
         OPERAND:dict(index="2410489f13f92ea83afea34165d226cf98ac45a67232a84cc1fb2537d83733b6",
                      pin="e57e89fc6f7ad7f2c305d038252d111c213708d9ffcb45f94bff3ea422a8fb4f",
                      evidence="cae2a10104eb8e23a94d2cdf46dc1b63a6316afda3546eed2186e8959ddd60a7")}


def _load(file,want=None,cap=8<<20):
    need(file.is_file() and file.resolve(strict=True)==file and 0<file.stat().st_size<=cap,
         "missing or unsafe public file "+file.name)
    data=file.read_bytes()
    need(len(data)<=cap and (want is None or digest(data)==want),"wrong public digest")
    return data


def _report(doc):
    return (json.dumps(doc,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def _package(name):
    """Only named, indexed predecessors. The operand uses its own role-based seal."""
    ref=PARENTS[name]
    path=BANK/name
    data=path/"data"
    index=json.loads(_load(path/"index.json",ref["index"]))
    n=12 if name==FIT else 0
    labels=({"plan.json"}|{f"{j:02}.{k}.json" for j in range(n)
                            for k in ("attempt","trace","result")} if n else
            {"plan.json","attempt.json","result.json"})
    files=index["files"]
    kind=name.rsplit("-",1)[0]
    catalog=json.loads(_load(BANK.parent/"catalog.json"))
    need(same(catalog["schema"],1) and same(catalog["studies"][name],dict(kind=kind,
         measurements=len(labels),registration=ref["pin"],stopped=False,stamp=ref["index"])),
         "unregistered parent")
    need(same(index["schema"],1) and same(index["study"],dict(kind=kind,pin=ref["pin"],
          evidence=ref["evidence"],stopped=False)) and set(files)==labels and
          data.resolve(strict=True)==data and {p.name for p in data.iterdir()}==labels
          and files["plan.json"]==ref["pin"] and (not n or pin(files)==ref["evidence"]),
          "parent package")
    body={k:_load(data/k,v) for k,v in files.items()}
    _load(path/"summary.json",index["summary_sha256"])
    report=_load(path/"verified.json",index["report_sha256"])
    return body,report


def _operand():
    _,raw=_package(OPERAND)
    ref=PARENTS[OPERAND]
    proof=A["operand"]((BANK/OPERAND/"data",ref["pin"],ref["evidence"]))
    need(_report(proof)==raw,"operand replay")
    return proof


def _parent_rows(ctx,plan,report,body):
    """Recompute numeric fields, active digests, observations and round-trip the indexed records."""
    end=0
    prev=pin(plan)
    results=[]
    for i,(j,r) in enumerate(zip(plan["jobs"],report["cases"],strict=True)):
        def item(k):
            return body[f"{i:02}.{k}.json"]
        need(item("attempt")==encode(dict(index=i,plan=pin(plan),previous=prev)),"parent order")
        raw,trace=item("result"),item("trace")
        row,t=lib["parse"](raw),lib["parse"](trace)
        need(trace==encode(t) and row["prompt_ids"] is row["text"] is None,
             "parent redaction")
        name,mode=S["SCHEDULE"][i]
        a=ctx["anchor"][PANEL[i//3]]
        need((j["name"],j["mode"])==(name,mode),"parent question")
        st=A["verify"](row,name,mode,ctx["operand"]["prefill_order"],a)
        ids=row["token_ids"]
        scores=F["grade"](ids,a["target"])
        P["expect"](r,index=i,name=name,mode=mode,token_ids=ids,callback_ns=row["callback_ns"],
            exact=scores["exact"],stop=scores["stop"],visible_ids=scores["visible"],
            correct_positions=sum(scores["position"]),state=st,failures=[],
            resident_bytes=row["resident_bytes"],phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"])
        if mode=="off":
            off=row
        else:
            chk=A["compare"](off,row,mode)
            need(not chk["state_holds"] and same(chk,r["comparison"]),"parent planes")
        if mode!="fit":
            need(same(row["active_kv"],a["kv"]) and ids==a["ids"],"prior state")
        before=t.pop("before")
        L["idle"](before)
        need(set(t)==lib["TRACE"] and type(t["spawn_ns"]) is int and t["spawn_ns"]>end,"parent process")
        lib["fields"](t,"trace",index=i,previous_sha256=prev,preflight_swapouts=0,
                      checkpoint_sha256=plan["checkpoint"])
        last=max(row["ttft_s"]+63/row["decode_tps"],row["first_text_s"])
        proc=lib["classic"]["process"](t,j["command"],ctx["prior_binary"],last)
        elapsed=proc["elapsed_s"]
        clocks=[0]+[s["seconds"] for s in t["samples"]]+t["missed"]+[elapsed]
        gap=round(1e9*max(b-a for a,b in zip(clocks,clocks[1:])))
        need(proc["power"]=="AC Power" and type(t["exit_poll"]) is bool and proc["samples"]>=2
             and proc["missed_polls"]==proc["possible_exit_polls"]==int(t["exit_poll"])
             and (not t["exit_poll"] or elapsed-t["missed"][0]<.5) and 0<gap<=1500000000
             and st["last_callback_ns"]<=elapsed*1e9 and elapsed<=360 and
             0<max(st["mlx_peak_bytes"],r["resident_bytes"],r["phys_footprint_peak_bytes"],
                   proc["sampled_peak_bytes"])<LIMIT,"parent resource")
        P["expect"](r,peak_bytes=proc["sampled_peak_bytes"],samples=proc["samples"],max_gap_ns=gap,
                    power=proc["power"],swapouts=0,before=before,elapsed_s=elapsed,
                    exit_misses=proc["possible_exit_polls"])
        end=t["spawn_ns"]+round(1e9*t["wall_s"])
        prev=digest(trace)
        if mode=="fit":
            first=st["first_difference"]
            through=first if first is not None and first<=min(scores["visible"],a["grade"]["visible"]) else None
            need(same(r["first_difference_through_stop"],through),"first visible change")
            results.append(dict(question=PANEL[i//3],prior_fields=sum(a["grade"]["position"]),
                fields=sum(scores["position"]),stop_index=scores["visible"],
                strict_stop=scores["strict"],first_change=st["first_difference"],
                changed_before_or_at_stop=through,changed_ids=len(st["differences_vs_anchor"])))
    return end,results


def _parents(extra=None):
    proof=_operand()
    body,raw=_package(FIT)
    plan,doc=lib["parse"](body["plan.json"]),json.loads(raw)
    need(same(doc["operand"],proof) and _report(doc)==raw,"prerequisite mismatch")
    approval=dict(parent_pin=PARENT_PIN,parent_evidence=PARENT_EVIDENCE,**(extra or {}))
    ctx=_accept(plan,doc,approval)
    end,rows=_parent_rows(ctx,plan,doc,body)
    return ctx,end,rows,raw


def parents():
    """Reports only pinned prior measurements. Does not reconstruct tokenizer output."""
    ctx,_,rows,_=_parents()
    prior=[a["grade"] for a in ctx["anchor"].values()]
    distinct=dict(questions=len(prior),strict_stopped=sum(x["strict"] for x in prior),
                  fields=sum(sum(x["position"]) for x in prior),positions=sum(len(x["position"]) for x in prior))
    need(list(distinct.values())==[10,8,61,64],"panel accounting")
    return dict(prerequisites=PARENTS,preparation=ctx["operand"]["prefill_order"],controls=8,
                prior_32k=distinct,prior_8k=ctx["short"],
                fit_32k=dict(questions=len(rows),strict_stopped=sum(r["strict_stop"] for r in rows),
                    fields=sum(r["fields"] for r in rows),original_fields=sum(r["prior_fields"] for r in rows),
                    positions=len(rows)*8),
                fitted_transfer_questions_measured=0,
                predictions_checked=12*64,plane_hashes_checked=12*240*2,fit=rows,
                possible_exit_miss_rows=[r["index"] for r in ctx["panel"] if r["exit_misses"]],
                transfer_measured=False,primary_scorer_replayed=False,**NO_CREDIT)


def _inventory(folder,plan_pin,evidence):
    need(valid(plan_pin) and valid(evidence) and plan_pin!=evidence,"two independent digests required")
    need(folder.is_dir() and folder.resolve(strict=True)==folder,"data directory")
    allowed={"plan.json"}|{f"{i:02}.{s}.json" for i in range(21)
                            for s in ("attempt","trace","result","failure")}
    names={p.name for p in folder.iterdir()}
    need("plan.json" in names<=allowed,"unexpected files")
    raw=_load(folder/"plan.json",plan_pin)
    files={k:digest(_load(folder/k)) for k in names}
    need(files["plan.json"]==plan_pin and pin(files)==evidence,"record digest")
    return raw


def _approval(plan):
    tag=plan["parent"]
    need(type(tag) is dict and type(tag["head"]) is str and re.fullmatch("[a-f0-9]{40}",tag["head"])
         and int(tag["head"],16)>0 and valid(tag["cutover"]) and tag["parent_pin"]==PARENT_PIN
         and tag["parent_evidence"]==PARENT_EVIDENCE and len(set(tag.values()))==6,"parent stamps")
    return dict(head=tag["head"],cutover=tag["cutover"])


def _status(doc,stopped,partial):
    failed=doc["first_failure"] is not None
    need((stopped is None or type(stopped) is bool and stopped is failed)
         and type(partial) is bool and (doc["complete"] or failed or partial),"terminal status")
    return doc


def replay(folder,pin,evidence,tokenizer,*,stopped=None,partial=False):
    """Verify a sanitized inner chain. Outer hardware and operator authority remain separate."""
    try:
        folder=Path(folder).absolute()
        raw=_inventory(folder,pin,evidence)
        plan=lib["parse"](raw)
        ctx,end,_,expected=_parents(_approval(plan))
        binary=plan["registered_cli"]["k32"]
        need(raw==encode(registration(ctx,G["STAGE"],binary)),"registration drift")
        tok=Path(tokenizer).absolute()
        tok_sha=ctx["old"]["inputs"]["tokenizer.json"]
        _load(tok,tok_sha,64<<20)
        operand=ctx["operand"]
        primary=S["Study"](tok,(BANK/OPERAND/"data",operand["pin"],operand["evidence"]))
        parent=primary.replay(BANK/FIT/"data",PARENT_PIN,evidence=PARENT_EVIDENCE)
        need(_report(parent)==expected,"parent primary replay drift")
        def bind(fn,**changes):
            fn2=S["bind"](fn,**changes)
            fn2.__defaults__,fn2.__kwdefaults__=fn.__defaults__,fn.__kwdefaults__
            return fn2
        verify=Review(ctx,G["STAGE"],binary,primary.tok,_reader(globals(),ctx,primary,bind))
        verify.after=end
        doc=verify.replay(folder,pin,evidence,partial=partial)
        _load(tok,tok_sha,64<<20)
        need(_inventory(folder,pin,evidence)==raw,"changed during replay")
        return _status(doc,stopped,partial)
    except (OSError,TypeError,KeyError,IndexError,AttributeError,OverflowError,ZeroDivisionError) as exc:
        raise ValueError("unavailable or invalid replay data") from exc


def summary(doc):
    """Summarize the object returned by replay. Never infer a measurement from a pending role."""
    rows=doc["cases"]
    count=len(rows)
    failure=doc["first_failure"]
    complete=doc["complete"]
    need(doc["spent"]==count<=21 and doc["pending"]==list(range(count,21)) and
         complete is (count==21 and failure is None) and
         (doc["full_panel_if_complete"] is not None)==complete and doc["sentinel_denominator"]==0 and
         all(doc[k] is v for k,v in NO_CREDIT.items()),"unauthenticated claim")
    bad=[r for r in rows if r["failures"]]
    need((not bad and failure is None) or (len(bad)==1 and bad[0] is rows[-1] and
         same(failure,dict(index=count-1,codes=bad[0]["failures"]))),"terminal record")
    by_question=[]
    for role,name in enumerate(NAMES):
        trials=rows[role*3:role*3+3]
        for j,r in enumerate(trials):
            need(r["index"]==role*3+j and r["name"]==name and
                 r.get("mode",MODES[j])==MODES[j],"role order")
        fit=trials[2] if len(trials)==3 and "answer" in trials[2] else None
        answer=fit and fit["answer"]
        failed=bool(trials and trials[-1]["failures"])
        state=("stopped" if failed else "passed" if fit else "partial" if trials else "unattempted")
        by_question.append(dict(question=name,subject="reproduction" if role==0 else "retention",
            status=state,spent=len(trials),modes_observed=[r["mode"] for r in trials if "answer" in r],
            control_pair_verified=len(trials)>=2 and all(not r["failures"] for r in trials[:2]),
            prior_full_state=trials[0].get("prior_full_state") if trials else None,
            fitted_result=None if not fit else dict(fields=answer["correct"],total=fit["visible_fields"],
                literal=sum(answer["raw_slots"]),present=sum(answer["anywhere"]),losses=fit["losses"],
                canonical=answer["canonical"],strict_stopped=answer["strict_stopped"],
                stop=answer["stop_id"],stop_index=answer["stop_index"],foreign=answer["foreign"],
                private_correct=answer["private_correct"],first_difference=fit["first_through_stop"],
                changed_after_both_stops=fit["forced_tail_differences"])))
    measured=[r for r in rows if "answer" in r]
    peaks=[max(v) for v in zip(*(r["peaks"] for r in measured))]
    peak_axes=("sampled","mlx","resident","footprint")
    return dict(plan=doc["plan"],evidence=doc["evidence"],verdict=doc["verdict"],complete=complete,
        first_failure=failure,pending=doc["pending"],spent=count,planned=len(SCHEDULE),
        responses_checked=len(measured),prior_32k=doc["previous_32k"],prior_8k=doc["prior_8k"],
        parent_fit_questions=doc["parent_fit_questions"],parent_miss_rows=doc["parent_exit_misses"],
        sentinel_weight=0,additional_fit_attempts=doc["new_questions_attempted"],
        retained_questions=doc["retained_questions"],retained_fields=doc["retained_fields"],
        full_panel_if_complete=doc["full_panel_if_complete"],questions=by_question,
        observed_peaks=dict(zip(peak_axes,peaks,strict=True)) if measured else None,
        peak_metal_scratch=max((r["observed_scratch"] for r in measured),default=None),
        inferred_dispatches=sum(r["dispatches_inferred"] for r in measured),
        possible_exit_miss_rows=[r["index"] for r in measured if r["terminal_misses"]],
        outer_authority_verified=False,**NO_CREDIT)


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parents",action="store_true",help="Check the signed parent records without a tokenizer")
    p.add_argument("--data",type=Path)
    p.add_argument("--pin")
    p.add_argument("--evidence")
    p.add_argument("--tokenizer",type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--partial",action="store_true",help="Allow a clean incomplete prefix")
    group.add_argument("--stopped",action="store_true",help="Require a terminal failure")
    opt=p.parse_args()
    supplied=(opt.data,opt.pin,opt.evidence,opt.tokenizer)
    if opt.parents and not any(supplied) and not opt.partial and not opt.stopped:
        report=parents()
    elif not opt.parents and all(supplied):
        doc=replay(*supplied,stopped=True if opt.stopped else None,partial=opt.partial)
        report=summary(doc)
    else:
        p.error("Use --parents alone or supply --data, --pin, --evidence and --tokenizer")
    print(json.dumps(report,sort_keys=True,allow_nan=False,indent=2))


if __name__=="__main__":
    try:
        main()
    except (OSError,KeyError,TypeError,ValueError,ImportError,IndexError):
        raise SystemExit("Review refused. Check the registered sources, receipts and input dependencies.") from None
