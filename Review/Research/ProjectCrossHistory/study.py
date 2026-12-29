"""Seven single-process conditional probes. Only run can launch one."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
BANK = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
SOURCE = "55ce1d4b3d616b2a221a659089e609ff8f1f4073733b3a56d9446bf3959be95e"
STAGE = "56a286fd71df24d105599e9ef8045e819ba666b554790e0466dceaf6396da7c4"
MATCHED = "522af8116af92ed81795abf7d21671432e1ff578155a8f3cbdaae4b780cb0402"
ORDER = "e1fc0ffd50031de97cab4a2db680f5edfbf8d0a0a8eae73867dd27c323a232ca"
ORDER_INDEX = "e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c"
PREFIX = b"CROSSED "
N = 32704


def module(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("source drift")
    return runpy.run_path(str(path))


def bind(fn,**replace):
    """Private function namespace, no mutation of registered collectors."""
    return FunctionType(fn.__code__,dict(fn.__globals__,**replace),fn.__name__,fn.__defaults__,fn.__closure__)


src = module(HERE/"stage.py",SOURCE)
M = module(HERE.parent/"ProjectMatchedHistory/matched.py",MATCHED)
L = module(HERE.parent/"ProjectListOrder/study.py",ORDER)
lib,g,device,valid,check,digest,encode,bounded,write = (M[k] for k in
    ("lib","g","device","valid","check","digest","encode","bounded","write"))
parse,fields = lib["parse"],lib["fields"]
jobs = src["SCHEDULE"]
O,S,E = src["O"],src["S"],src["E"]
where = {O:1,S:5,E:2}


def published():
    """Only completed K32-02 and order-01 registrations. No matched-run discovery."""
    catalog = parse(bounded(BANK.parent/"catalog.json"))
    refs = {}
    for name,stamp,kind in (("k32-02",L["INDEX"],"selective"),("order-01",ORDER_INDEX,"list-order")):
        base = BANK/name
        idx = parse(bounded(base/"index.json",stamp))
        files = idx["files"]
        pin = files["plan.json"]
        fields(catalog["studies"][name],name,stamp=stamp,registration=pin,kind=kind,
               measurements=len(files),stopped=False)
        fields(idx["study"],name,pin=pin,evidence=digest(encode(files)),kind=kind,stopped=False)
        refs[name] = dict(pin=pin,evidence=idx["study"]["evidence"],index=stamp)
    check(refs["k32-02"]["pin"]==L["OLD"] and refs["k32-02"]["evidence"]==L["EVIDENCE"],"wrong prior")
    def get(name):
        return parse(bounded(base/"data"/name,files[name]))
    p = get("plan.json")
    fields(p,"ordered prompts",parent_pin=L["OLD"],parent_evidence=L["EVIDENCE"],runner=ORDER)
    report = parse(bounded(base/"verified.json",idx["report_sha256"]))
    fields(report,"unassisted",complete=True,failures=[],documents=1,plan_sha256=pin,
           evidence_sha256=refs["order-01"]["evidence"])
    ids = {}
    for q,i in where.items():
        fields(p["jobs"][i],"order",name=q,group="k32",prompt_file_sha256=src["PROMPTS"][q])
        ids[q] = get(f"{i:02}.result.json")["token_ids"]
        check(lib["valid_ids"](ids[q],64),"missing anchor")
        fields(report["cases"][i],"anchor",index=i,name=q,arm="k32",
               predictions_sha256=digest(encode(ids[q])[:-1]))
    trace = get("05.trace.json")
    return refs,ids,p,report,trace["spawn_ns"]+round(trace["wall_s"]*1e9)


def schedule(ids):
    check([ids[O][42],ids[S][42],ids[O][48],ids[E][48]]==[17,22,151645,220],"anchor decisions")
    result = []
    for i,(q,h,k) in enumerate(jobs):
        supplied = ids[h][:k]
        check(digest(encode(supplied))==src["PREFIXES"][h,k] and
              all(v==220 if j%7==6 else 15<=v<=24 for j,v in enumerate(supplied)),"wrong donor")
        # A difference at input j can first affect proposal j+1.
        common = next((j for j,t in enumerate(supplied) if ids[q][j]!=t),k)
        check(common==(k if q==h else 7),"unregistered shared prefix")
        name = f"{q}_{h}_{k}"
        result.append(dict(index=i,name=name,n=N,arm="k32",question=q,donor=h,prior_index=where[q],
                    donor_index=where[h],prior_ids_sha256=digest(encode(ids[q])[:-1]),
                    prompt_file_sha256=src["PROMPTS"][q],check_ids=common+1,
                    supplied_count=k,history_sha256=digest(encode(supplied)),
                    allocated=33792*48640,env={"OS_REQUIRE_POWER":"1"},
                    command=["probe",q+".ids.json","--kv-bits","4","--cross-history","teacher.json"]))
    return result


def receipt(j):
    return dict(M["receipt"](j),mode="crossed")


def stderr(raw,j):
    event = receipt(j)
    check(raw==PREFIX+encode(event),"receipt, cursor, echo or source drift")
    return event


def assess(proposals,anchor,supplied,j):
    k = j["supplied_count"]
    check(len(proposals)==k+1 and len(supplied)==k and digest(encode(supplied))==j["history_sha256"],
          "wrong history length or digest")
    prior = next((i for i,t in enumerate(proposals) if t!=anchor[i]),None)
    first_stop = next((i for i,t in enumerate(proposals) if t in M["STOPS"]),None)
    return dict(question=j["question"],donor=j["donor"],own=j["donor"]==j["question"],
                matched_prior=prior is None or prior>=j["check_ids"],checked_proposals=j["check_ids"],
                first_change_from_unassisted=prior,first_stop_proposal=first_stop,
                earlier_stop_proposed=first_stop is not None and first_stop<k,
                endpoint=k,proposal=proposals[k])


def contrasts(rows):
    result = {}
    for k,partner,a,b in ((42,1,3,4),(48,2,6,5)):
        natural = [rows[i]["proposals"][k] for i in (0,partner)]
        crossed = [rows[i]["proposals"][k] for i in (a,b)]
        check(natural==([17,22] if k==42 else [151645,220]),"control drift")
        pattern = ("question" if crossed==natural else "supplied_history" if crossed==natural[::-1]
                   else "unresolved")
        result[str(k)] = dict(own_indices=[0,partner],cross_indices=[a,b],own_proposals=natural,
            crossed_proposals=crossed,pattern=pattern,earlier_stop_proposed=any(
                rows[i]["earlier_stop_proposed"] for i in (a,b)))
    return result


def idle(x):
    check(type(x) is dict and set(x)=={"cpu_idle_pct","gpu_busy_pct"} and
          type(x["cpu_idle_pct"]) is list and len(x["cpu_idle_pct"])==2 and
          all(type(i) is int and 0<=i<=100 for i in x["cpu_idle_pct"]) and
          type(x["gpu_busy_pct"]) is int and 0<=x["gpu_busy_pct"]<=15,"prelaunch load")


# Keep the frozen response format, attempt chain, capture, polling and all original quality
# guards. Supply a distinct receipt mode and compare only shared proposal opportunities.
observe = bind(M["Study"].observation,PREFIX=PREFIX,stderr=stderr,assess=assess)


class Study:
    registered = M["Study"].registered
    response = M["Study"].response
    seal = M["Study"].seal

    def __init__(self,tokenizer):
        refs,ids,p,report,after = published()
        parent = L["Study"](tokenizer)
        order = refs["order-01"]
        earlier = parent.replay(BANK/"order-01/data",order["pin"],order["evidence"])
        check(encode(earlier)==encode(report) and parent.anchors["k32"]==ids[O],"published replay drift")
        self.tok,self.refs = parent.tok,refs
        self.objects = dict(zip(g["OBJECTS"],p["objects"],strict=True))
        self.blocked = set(p["registered_cli"].values())|set(parent.old["registered_cli"].values())
        self.old = SimpleNamespace(anchors={},after=after)
        self.jobs,self.data,self.teachers = schedule(ids),{},{}
        for j in self.jobs:
            q,h,k = j["question"],j["donor"],j["supplied_count"]
            name = j["name"]
            payload = parent.data[N,q][0]
            check(digest(payload)==j["prompt_file_sha256"],"question digest")
            self.data[N,name] = (payload,{},None,None)
            self.teachers[name] = (ids[h][:k],j)
            self.old.anchors[name,"k32"] = (ids[q],None)

    def plan(self,pins):
        check(set(pins)=={"k32"} and valid(pins["k32"]) and pins["k32"] not in self.blocked,"new binary")
        return dict(schema=1,study="cross_history",runner=digest(bounded(HERE/"study.py")),
                    source=SOURCE,stage=STAGE,matched_helper=MATCHED,list_helper=ORDER,prior=self.refs,
                    host=lib["classic"]["HOST"],inputs=lib["assets"]["inputs_sha256"],
                    checkpoint=lib["assets"]["checkpoint_sha256"],objects=self.objects,
                    power="AC Power",max_gpu_pct=15,max_gap_s=g["MAX_GAP"],jobs=self.jobs,
                    registered_cli=pins,conditional_only=True,release_qualified=False)

    def observation(self,raw,t,j,prev,end,pins):
        trace = dict(t)
        before = trace.pop("before")
        idle(before)
        row,end = observe(self,raw,trace,j,prev,end,pins)
        row["before"] = before
        data = parse(raw)
        if max(data["phys_footprint_peak_bytes"],data["resident_bytes"])>=12*g["GIB"]:
            row["failures"].append("memory_counters")
        return row,end

    def collect(self,root,pin):
        plan = self.registered(root,pin)
        names = {p.name for p in root.iterdir()}
        files = {"plan.json":pin}
        def read(name):
            data = bounded(root/name)
            files[name] = digest(data)
            return data
        rows,failures,prev,end,cursor = [],[],pin,self.old.after,0
        for i,j in enumerate(self.jobs):
            start,result,trace = [f"{i:02}.{k}.json" for k in ("attempt","result","trace")]
            if start not in names:
                break
            check(not failures and read(start)==encode(dict(index=i,plan=pin,previous=prev)),
                  "started after failure or changed attempt")
            cursor += 1
            if trace not in names:
                if result in names:
                    self.response(parse(read(result)),j)
                failures.append(dict(index=i,reasons=["interrupted"]))
                break
            raw = read(trace)
            t = parse(raw)
            check(raw==encode(t),"noncanonical trace")
            if "failed_phase" in t:
                phase,code = t["failed_phase"],t["exit_code"]
                check(phase in device["PHASES"] and (code is None or type(code) is int) and
                      raw==encode(dict(index=i,previous=prev,failed_phase=phase,exit_code=code)),"failure receipt")
                failures.append(dict(index=i,reasons=[phase],exit_code=code))
                break
            row,end = self.observation(read(result),t,j,prev,end,plan["registered_cli"])
            rows.append(row)
            if row["failures"]:
                failures.append(dict(index=i,reasons=row["failures"]))
            prev = digest(raw)
        check(names==set(files),"unexpected or missing records")
        return rows,[],failures,files,prev,cursor,end

    def replay(self,root,pin,partial=False,evidence=None):
        rows,_,failures,files,_,cursor,_ = self.collect(Path(root),pin)
        stamp = digest(encode(files))
        check(cursor>0 and (partial or cursor==len(jobs)) and (evidence is None or evidence==stamp),
              "incomplete study or changed evidence")
        ok = not partial and len(rows)==len(jobs) and not failures
        return dict(plan_sha256=pin,evidence_sha256=stamp,prior=self.refs,complete=ok,partial=partial,
                    attempts=cursor,processes=len(rows),rows=rows,failures=failures,documents=1,
                    contrasts=contrasts(rows) if ok else {},conditional_only=True,
                    release_qualified=False,timing_eligible=False,eligible_for_unseen=False,
                    scope="One seen logbook. Compare next-ID decisions only, no answer credit.")


def agreement(cross,matched):
    """Optional additional consistency check. Call only on two independently replayed reports."""
    refs,ids,_,_,_ = published()
    for r,num in ((cross,7),(matched,8)):
        fields(r,"complete replay",complete=True,partial=False,conditional_only=True,release_qualified=False,
               failures=[],processes=num,attempts=num)
        check(len(r["rows"])==num and all(x["failures"]==[] for x in r["rows"]),"incomplete rows")
    fields(cross,"crossed parent",prior=refs)
    fields(matched["prior"],"matched parent",plan=L["OLD"],evidence=L["EVIDENCE"],rows_bound=18,rows_replayed=18)
    a,b = cross["rows"][0],matched["rows"][3]
    fields(a,"own",index=0,question=O,donor=O,arm="k32",endpoint=48,supplied_count=48,
           prompt_sha256=src["PROMPTS"][O],history_sha256=src["PREFIXES"][O,48])
    fields(b,"matched",index=3,case="archive_logbook",arm="k32",prior_index=12,prior_first_error=48,
           supplied_count=55,prompt_sha256=src["PROMPTS"][O],history_sha256=M["src"]["HISTORY"]["archive_logbook"])
    check(lib["valid_ids"](a["proposals"],49) and lib["valid_ids"](b["proposals"],56)
          and a["proposals"]==b["proposals"][:49]==ids[O][:49],"prior disagreement")
    return dict(own_index=0,matched_index=3,equal_proposals=49,last=48,stop=151645)


def builds(study,paths):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.is_file() and not cli.is_symlink() and os.access(cli,os.X_OK),"binary")
    root = cli.parent
    manifest = parse(bounded(root/"stage.json",STAGE))
    fields(manifest,"source",allowed=src["ALLOWED"],prompts=src["PROMPTS"],profile="k32",
           mode="crossed_history",cross_parent=src["PARENT"],kv_group_size={"key":32,"value":64},
           row_bytes=48640,kv_bits=4)
    for name,h in manifest["output"].items():
        check(not Path(name).is_absolute() and ".." not in Path(name).parts and
              (root/name).resolve()==root.resolve()/name,"unsafe input")
        bounded(root/name,h)
    check(bounded(root/"build-inputs.json")==encode(dict(stage=STAGE,objects=study.objects)),"build objects")
    return {"k32":lib["driver"]["file_hash"](cli)}


def capture(c,*args):
    # The matched collector checks power and system swap immediately after preflight.
    # Measure aggregate load after the file hashes, just before this check.
    check(os.environ.get("OS_REQUIRE_POWER")=="1","AC supervisor required")
    pre = runpy.run_path(str(HERE.parents[1]/"scripts/compare.py"))["pre_run_load"]
    api = c["lib"]
    checks = []
    def inspect(model,cli):
        bound = api["reg"]["inspect"](model,cli)
        if not checks:
            checks.append(pre())
            idle(checks[0])
        return bound
    def observe(pid,start):
        s = api["driver"]["observe"](pid,start)
        if api["classic"]["estimate"](s)>=12*g["GIB"]:
            raise RuntimeError("sampled memory")
        return s
    hooked = dict(api,reg=dict(api["reg"],inspect=inspect),driver=dict(api["driver"],observe=observe))
    kept,t = device["capture"](dict(c,lib=hooked),*args)
    return kept,dict(t,before=checks[0])


run = bind(M["run"],ORDER=jobs,builds=builds,stderr=stderr,device=dict(device,capture=capture))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("init","run","seal","replay"))
    p.add_argument("root",type=Path)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--k32",type=Path)
    p.add_argument("--pin")
    p.add_argument("--index",type=int,choices=range(7))
    p.add_argument("--partial",action="store_true")
    p.add_argument("--evidence")
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    physical = a.mode in ("init","run")
    if (a.mode=="init")!=(a.pin is None) or (a.pin is not None and not valid(a.pin)):
        p.error("supply an external --pin except for init")
    if (physical!=(a.k32 is not None) or (a.mode=="run")!=(a.index is not None)
            or (a.mode=="seal")!=(a.out is not None) or (physical and (a.partial or a.evidence is not None))
            or (a.mode=="replay" and not valid(a.evidence))):
        p.error("check --k32, --index, --out and --evidence for this mode")
    os.umask(0o077)
    study = Study(a.tokenizer)
    if physical:
        paths = {"k32":a.k32.absolute()}
    if a.mode=="init":
        raw = encode(study.plan(builds(study,paths)))
        a.root.mkdir(mode=0o700,parents=True)
        write(a.root/"plan.json",raw)
        print(digest(raw))
    elif a.mode=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        check(os.environ.get("OS_REQUIRE_POWER")=="1","AC supervisor required")
        run(study,a.root,a.pin,a.index,paths,Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True))
    else:
        if a.mode=="seal":
            report = study.seal(a.root,a.pin,a.out,a.partial,a.evidence)
        else:
            report = study.replay(a.root,a.pin,a.partial,a.evidence)
        print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
