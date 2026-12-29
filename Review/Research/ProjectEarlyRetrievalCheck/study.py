"""Fresh, nine-process maximum diagnostic of the final 64 prompt keys. Only run launches."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ORDER = "e1fc0ffd50031de97cab4a2db680f5edfbf8d0a0a8eae73867dd27c323a232ca"
REVIEW = "1ae9f0a08a71be519c65f7768809cddf32977f5f605a349b9c64fa35efe116d0"
STAGER = "c9611710a5727bd58ab3ceb00160acb5d26d60572623f33abbb335393f8be250"
TAIL = "b6604f58a4191cf218a5a92de0b380afc8385ac4312f5e8494860c40e3d9b690"
PIN = "f4be20c2b73875909398f2d2683a71af58c9f9f49e9f817310acd25499959680"
EVIDENCE = "34c4cd2934189c4a612ca8e82e1f34f5e7a9a59d104c2a8fda0caf906651a6a8"

path = HERE.parent/"ProjectListOrder/study.py"
if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != ORDER:
    raise ValueError("list-order source changed")
O = runpy.run_path(str(path))
V = O["trusted"](HERE.parent/"ProjectEarlyRetrieval/review.py", REVIEW)
check, read, digest, encode, write, parse = (O[k] for k in ("check","read","digest","encode","write","parse"))
g, N = O["g"], O["N"]
CASES = ("sham","original","exchange")
MODES = ("reference","shadow","bf16")
SCHEDULE = [(name,mode) for name in CASES for mode in MODES]
check(V["MODES"] == MODES and V["PROMPTS"] == O["stage"]["INPUTS"] and
      V["N"] == N == 32704, "scope drift")
EXTRAS = {"active_kv","native_active_rows","early_keys"}


def inputs(objects):
    return encode(dict(stage=V["STAGE"],objects=dict(zip(g["OBJECTS"],objects,strict=True))))


def proof(paths, old):
    """Recheck the frozen stage, its complete output tree and exact Release-object receipt."""
    cli = paths["k32"]
    check(cli.name == "oscilla" and cli.resolve() == cli and cli.is_file() and
          os.access(cli,os.X_OK), "executable identity")
    receipt = parse(read(cli.parent/"stage.json",V["STAGE"]))
    check(receipt["profile"] == "early-k32" and receipt["order_stage"] == O["STAGES"]["k32"]
          and receipt["kv_group_size"] == O["WIDTH"]["k32"] and receipt["modes"] == list(MODES)
          and receipt["prompts"] == {"32704/"+case:h for case,h in V["PROMPTS"].items()}, "source identity")
    for name,pin in (("stage.py",STAGER),("Tail.swift.in",TAIL)):
        check(receipt["generator"]["ProjectEarlyRetrieval/"+name] == pin, "generator identity")
        read(HERE.parent/"ProjectEarlyRetrieval"/name,pin)
    for name,pin in receipt["output"].items():
        O["stage"]["read"](cli.parent/name,pin)
    check(read(cli.parent/"build-inputs.json") == inputs(old["objects"]), "linked object identity")
    return {"k32":digest(cli.read_bytes())}


def parent(study):
    """Independently replay the sealed order experiment, including its two original anchors."""
    src = V["ARCHIVE"]
    idx = parse(read(src/"index.json",V["INDEX"]))
    check(idx["study"] == dict(kind="list-order",pin=PIN,evidence=EVIDENCE,stopped=False),
          "wrong parent study")
    report = study.replay(src/"data", PIN, EVIDENCE)
    plan, _, files, _, end = study.collect(src/"data",PIN)
    check(files == idx["files"] and report["complete"] and not report["failures"] and
          encode(report) == encode(parse(read(src/"verified.json",idx["report_sha256"]))),
          "parent replay drift")
    return plan,end


def decision(name, a, b):
    """The frozen answer score and the additional retention checks stay separate."""
    delta = {}
    for metric in ("official","raw_slot","anywhere"):
        old = {key for key,slot in a["slots"].items() if slot[metric]}
        new = {key for key,slot in b["slots"].items() if slot[metric]}
        delta[metric] = dict(gained=sorted(new-old),lost=sorted(old-new))
    failures = []
    for metric in ("official","raw_slot"):
        if delta[metric]["lost"]:
            failures.append(metric+"_loss")
    if delta["anywhere"]["lost"]:
        failures.append("supplemental_retention_hold")
    if a["exact"] and not b["exact"]:
        failures.append("strict_loss")
    if not b["visible"]:
        failures.append("no_visible_answer")
    if b["stop"] != a["stop"] or b["stop"] is None:
        failures.append("ordinary_stop_changed")
    if (b["shape"] != "plain" or b["malformed_runs"] or b["numeric_runs"] < a["numeric_runs"]
            or a["format_ok"] and not b["format_ok"]):
        failures.append("format_loss")
    if name == "sham" and not all("Birch" in delta[m]["gained"] and
                                  b["slots"]["Birch"]["slot"] == 7 for m in ("official","raw_slot")):
        failures.append("birch_not_recovered")
    if name != "exchange" and b["correct_positions"] <= a["correct_positions"]:
        failures.append("no_positional_gain")
    return dict(changes=delta,strict_gain=b["exact"] and not a["exact"],
                strict_loss=a["exact"] and not b["exact"],quality_holds=failures)


class Study(O["Study"]):
    def __init__(self,tokenizer):
        old = O["Study"](tokenizer)
        self.order_plan,self.after = parent(old)
        self.lib,self.tok,self.old = old.lib,old.tok,old.old
        self.codes,self.orders = old.codes,old.orders
        self.data = {(N,name):old.data[N,name] for name in CASES}
        for name in CASES:
            V["authorize"](name,self.data[N,name][0])

    def plan(self,binaries):
        check(set(binaries)=={"k32"} and V["kv"]["stamp"](binaries["k32"]) and
              all(binaries["k32"] not in p["registered_cli"].values() for p in (self.old,self.order_plan)),
              "new executable required")
        jobs = []
        for i,(name,mode) in enumerate(SCHEDULE):
            jobs.append(dict(index=i, name=name, mode=mode, group="k32", n=N, order=self.orders[name],
                command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                prompt_file_sha256=V["PROMPTS"][name], changed_ids=O["DIFFS"][name],
                allocated=V["ROUTE"]["kv_allocated_bytes"],
                anchor_sha256=O["stamp"](V["anchors"](name))))
        return dict(schema=1,study="early-keys",runner=digest(read(Path(__file__))),collector=O["COLLECTOR"],
                    list_order=ORDER,stager=STAGER,tail=TAIL,stage=V["STAGE"],review=REVIEW,logical=V["LOGICAL"],
                    parent_index=V["INDEX"],parent_pin=PIN,parent_evidence=EVIDENCE,
                    host=self.old["host"],checkpoint=self.old["checkpoint"],inputs=self.old["inputs"],
                    objects=self.old["objects"],build_inputs=digest(inputs(self.old["objects"])),
                    registered_cli=binaries,jobs=jobs,max_gap_s=g["MAX_GAP"],
                    required_gains={"sham":"Birch","original":"additional position","exchange":"preserve exact"},
                    retain=["official","raw_slot","anywhere","exact","format","ordinary stop","visible"],
                    release_qualified=False,timing_eligible=False,eligible_for_unseen=False)

    def response(self,row,job):
        check(EXTRAS <= row.keys(),"missing state")
        return super().response({k:v for k,v in row.items() if k not in EXTRAS},job)

    def collect(self,root,pin):
        # The inherited chain scanner calls describe in strict index order. Keep
        # only this scan's redacted controls in memory for the next comparison.
        self.controls = {}
        return super().collect(root,pin)

    def describe(self,job,row,proc):
        name,mode,index = job["name"],job["mode"],job["index"]
        check((name,mode)==SCHEDULE[index], "unexpected mode")
        ids = row["token_ids"]
        answer = O["grade"](self.tok,ids,self.codes,self.orders[name])
        failures = [] if proc["sampled_below_12_gib"] else ["memory"]
        result = dict(**answer,mode=mode,token_ids=ids,failures=failures,
                      ttft_s=row["ttft_s"],first_text_s=row["first_text_s"],
                      forced_s=row["ttft_s"]+63/row["decode_tps"],elapsed_s=proc["elapsed_s"],
                      peak_bytes=proc["sampled_peak_bytes"],samples=proc["samples"],
                      exit_misses=proc["possible_exit_polls"],power=proc["power"],swapouts=proc["swapouts"])
        try:
            result["state"] = V["verify"](row,name,mode)
        except ValueError as exc:
            # These two faults occur only after marker, state, route, IDs and
            # privacy checks. Preserve well-formed wrong trajectories.
            if str(exc) not in ("changed MLX first ID","reference or shadow diverged"):
                raise
            failures.append("first_id" if str(exc)=="changed MLX first ID" else "anchor_drift")
            return result
        clean = dict(row,prompt_ids=None,text=None)
        if mode=="reference":
            self.controls = {"reference":clean}
            return result
        ref = self.controls["reference"]
        if mode=="shadow":
            self.controls["shadow"] = clean
        try:
            result["comparison"] = V["compare"](name,ref,self.controls["shadow"],clean if mode=="bf16" else None)
        except ValueError as exc:
            # Each individual record has already passed the fixed schema.
            reasons = {"different prompt KV":"prompt_kv","different sidecar_sha256":"sidecar",
                       "different sample_sha256":"witness","same IDs changed layer 0":"layer_zero",
                       "different consumed IDs with identical final state":"final_kv"}
            failures.append("shadow_kv" if mode=="shadow" else reasons.get(str(exc),"state_mismatch"))
            return result
        if mode=="bf16":
            base = O["grade"](self.tok,ref["token_ids"],self.codes,self.orders[name])
            result["quality"] = decision(name,base,answer)
            failures.extend(result["quality"]["quality_holds"])
        return result

    def replay(self,root,pin,evidence=None,partial=False):
        _,rows,files,_,_ = self.collect(root,pin)
        stamp = digest(encode(files))
        check(evidence is None or evidence==stamp,"evidence drift")
        for r in rows:
            r.setdefault("mode",SCHEDULE[r["index"]][1])
        failures = [dict(index=r["index"],codes=r["failures"]) for r in rows if r["failures"]]
        complete = len(rows)==len(SCHEDULE) and not failures
        check(rows and (complete or partial or failures),"unfinished")
        triplets = [dict(name=r["name"],indices=[i-2,i-1,i],comparison=r.get("comparison"),
                         quality=r.get("quality"),accepted=not r["failures"])
                    for i,r in enumerate(rows) if r["mode"]=="bf16" and "token_ids" in r]
        return dict(plan_sha256=pin,evidence_sha256=stamp,parent_pin=PIN,parent_evidence=EVIDENCE,
                    complete=complete,failures=failures,cases=rows,triplets=triplets,
                    pending=list(range(len(rows),len(SCHEDULE))),documents=1,release_qualified=False,
                    eligible_for_unseen=False,timing_eligible=False,original_gate_unchanged=True)


def bind(fn,**values):
    """Make a private copy of the pinned helper's globals. Never patch a shared module."""
    return FunctionType(fn.__code__,dict(fn.__globals__,**values))


def capture(study,cli,model,job,binary,previous,temp):
    """Keep G32's exact polling and attestations. Add only the registered selector to Popen."""
    mode = job["mode"]
    check((job["name"],mode)==SCHEDULE[job["index"]],"wrong invocation")
    V["authorize"](job["name"],study.data[N,job["name"]][0])
    def invoke(command,*,env,**kwargs):
        check("OS_EARLY_KEYS" not in env,"unregistered selector")
        return subprocess.Popen(command,env=dict(env,OS_EARLY_KEYS=mode),**kwargs)
    process = SimpleNamespace(Popen=invoke,DEVNULL=subprocess.DEVNULL,
                              SubprocessError=subprocess.SubprocessError,TimeoutExpired=subprocess.TimeoutExpired)
    return bind(g["capture"],subprocess=process)(study,cli,model,job,binary,previous,temp)


# Identical attempt ordering, resource checks, phase failures and private cleanup.
run = bind(O["run"],SCHEDULE=SCHEDULE,proof=proof,g=dict(g,capture=capture))


def main():
    parser = ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action",required=True)
    for mode in ("init","run","replay","seal"):
        p = subs.add_parser(mode)
        p.add_argument("folder",type=Path)
        if mode!="init":
            p.add_argument("--pin",required=True)
        if mode!="run":
            p.add_argument("--tokenizer",required=True,type=Path)
        else:
            p.add_argument("--index",type=int,choices=range(len(SCHEDULE)),required=True)
        if mode in ("init","run"):
            p.add_argument("--cli",type=Path,required=True)
        if mode=="seal":
            p.add_argument("--out",type=Path,required=True)
        if mode=="replay":
            p.add_argument("--partial",action="store_true")
            p.add_argument("--evidence")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        args.tokenizer = model/"tokenizer.json"
    study = Study(args.tokenizer)
    if args.action in ("init","run"):
        paths = {"k32":args.cli.absolute()}
    if args.action=="init":
        raw = encode(study.plan(proof(paths,study.old)))
        args.folder.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(args.folder/"plan.json",raw)
        print(digest(raw))
        return
    if args.action=="run":
        report = run(study,args.folder,args.pin,args.index,paths,model)
        print(json.dumps(dict(index=args.index,failures=report["failures"],pending=report["pending"])))
    else:
        if args.action=="replay":
            check(args.partial or args.evidence,"supply sealed evidence")
            report = study.replay(args.folder,args.pin,args.evidence,args.partial)
        else:
            report = study.seal(args.folder,args.pin,args.out)
        print(json.dumps(report,allow_nan=False,sort_keys=True,indent=2))
    if report["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Early-key diagnostic rejected. Check the source, pins, host and records.") from None
