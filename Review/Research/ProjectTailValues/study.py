"""Tail-value comparison. Every action requires a replayable, independently pinned key-only negative."""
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
RUNNER = "e6d6cd5779e7c750563face62fd866c1dc69f616ae30ef0affd97da61322b67e"
STAGER = "73a63c51e5a91dde9214d561cbb08fbdea6e6889a7ec3ca186c4d19efc9533ef"
STAGE = "1541075b756bed8505c9c991a50b67083d327a85b441180346637cf6f53a9dfe"
path = HERE.parent/"ProjectEarlyRetrievalCheck/study.py"
if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != RUNNER:
    raise ValueError("changed key-only runner")
E = runpy.run_path(str(path))
O,V,g,bind = (E[k] for k in ("O","V","g","bind"))
check,read,parse,digest,encode,write = (E[k] for k in ("check","read","parse","digest","encode","write"))
stager = O["trusted"](HERE/"stage.py",STAGER)
check(stager["KEYS"] == V["STAGE"],"wrong parent stage")
TAGS = {"reference":0,"shadow":0xb610,"bf16":0xb611}


def negative(base,root,pin,evidence):
    """Only a scored sham negative can start a comparison. Reject an operational failure."""
    check(all(V["kv"]["stamp"](h) for h in (pin,evidence)), "external key pins required")
    report = base.replay(root,pin,evidence)
    plan,rows,files,_,end = base.collect(root,pin)
    check(digest(encode(files))==evidence and report["cases"]==rows and len(rows)==3
          and not report["complete"] and len(report["triplets"])==1, "expected only sham")
    a,b,c = rows
    holds = c.get("quality",{}).get("quality_holds",[])
    check(not a["failures"] and not b["failures"] and c["failures"]==holds
          and "birch_not_recovered" in holds and c["comparison"]["candidate_checked"]
          and c["comparison"]["controls_match"], "not a clean key-only negative")
    src = parse(read(root/"01.result.json",files["01.result.json"]))["early_keys"]
    return dict(pin=pin,evidence=evidence,stage=plan["stage"],binary=plan["registered_cli"]["k32"],
                prefill=a["state"]["prefill_sha256"],final=a["state"]["final_sha256"],
                key_sidecar=src["sidecar_sha256"],key_sample=src["sample_sha256"],
                key_ids=c["predictions_sha256"],holds=holds),end


def linked(objects):
    return encode(dict(stage=STAGE,objects=dict(zip(g["OBJECTS"],objects,strict=True))))


def proof(paths,old):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.is_file() and cli.resolve()==cli and os.access(cli,os.X_OK),"binary")
    stage = parse(read(cli.parent/"stage.json",STAGE))
    check(stage["profile"]=="tail-values-k32" and stage["key_control"]==V["STAGE"]
          and stage["generator"]["ProjectTailValues/stage.py"]==STAGER,"wrong overlay")
    for name,h in stage["output"].items():
        O["stage"]["read"](cli.parent/name,h)
    check(read(cli.parent/"build-inputs.json")==linked(old["objects"]),"linked objects")
    return {"k32":digest(cli.read_bytes())}


def normalized(row,job):
    """Check the distinct wire receipt before invoking the original geometry and state checks."""
    check("early_keys" not in row and "tail_values" in row,"plane confusion")
    raw = row["tail_values"]
    mode = job["mode"]
    expected = V["receipt"](job["name"],mode,raw["sidecar_sha256"],raw["sample_sha256"])
    check(encode(raw)==encode(dict(expected,schema=2,plane="value",tag=TAGS[mode])),"value witness")
    out = row.copy()
    del out["tail_values"]
    return dict(out,early_keys=expected)


class Study(E["Study"]):
    def __init__(self,tokenizer,keys):
        # One pinned tokenizer and only the three public questions.
        base = E["Study"](tokenizer)
        self.__dict__.update(vars(base))
        root,pin,receipt = keys
        self.keys,self.after = negative(base,Path(root),pin,receipt)

    def plan(self,binaries):
        old = super().plan(binaries)
        check(binaries["k32"]!=self.keys["binary"],"key binary reused")
        order_index = old.pop("parent_index")
        return dict(old,study="tail-values",runner=digest(read(Path(__file__))),key_runner=RUNNER,
                    stage=STAGE,stager=STAGER,build_inputs=digest(linked(self.old["objects"])),
                    order_pin=E["PIN"],order_evidence=E["EVIDENCE"],keys=self.keys,
                    order_index=order_index,parent_pin=self.keys["pin"],parent_evidence=self.keys["evidence"],
                    plane="value",tags=TAGS,interval=[32640,32704])

    def response(self,row,job):
        return super().response(normalized(row,job),job)

    def describe(self,job,row,proc):
        result = super().describe(job,normalized(row,job),proc)
        marker,mode = row["tail_values"],job["mode"]
        result["value_tag"] = marker["tag"]
        if job["name"]=="sham" and "state" in result:
            state = result["state"]
            if state["prefill_sha256"]!=self.keys["prefill"] or (
                    mode!="bf16" and state["final_sha256"]!=self.keys["final"]):
                result["failures"].append("key_parent_state_drift")
            if mode!="reference" and (marker["sidecar_sha256"]==self.keys["key_sidecar"]
                                     or marker["sample_sha256"]==self.keys["key_sample"]):
                result["failures"].append("key_witness_repeated")
        return result

    def replay(self,root,pin,evidence=None,partial=False):
        out = super().replay(root,pin,evidence,partial)
        rows = out["cases"]
        comparable = (len(rows)>=3 and rows[2].get("comparison",{}).get("candidate_checked") is True
                      and rows[2]["failures"]==rows[2]["quality"]["quality_holds"])
        return dict(out,parent_pin=self.keys["pin"],parent_evidence=self.keys["evidence"],
                    order_pin=E["PIN"],order_evidence=E["EVIDENCE"],plane="value",
                    sham_comparable=comparable,key_sham_holds=self.keys["holds"],
                    key_sham_ids_sha256=self.keys["key_ids"],independently_qualified=False)


def value_env(env):
    options = env.copy()
    check("OS_TAIL_VALUES" not in options and options.get("OS_EARLY_KEYS") in TAGS,"ambiguous mode")
    options["OS_TAIL_VALUES"] = options.pop("OS_EARLY_KEYS")
    return options


def invoke(command,*,env,**kwargs):
    return subprocess.Popen(command,env=value_env(env),**kwargs)


process = SimpleNamespace(Popen=invoke,DEVNULL=subprocess.DEVNULL,SubprocessError=subprocess.SubprocessError,
                          TimeoutExpired=subprocess.TimeoutExpired)
capture = bind(E["capture"],subprocess=process)
run = bind(E["run"],proof=proof,g=dict(g,capture=capture))


def main():
    p = ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action",required=True)
    for action in ("init","run","seal","replay"):
        q = actions.add_parser(action)
        q.add_argument("folder",type=Path)
        q.add_argument("--keys",nargs=3,metavar=("DATA","PIN","SHA"),required=True)
        if action!="init":
            q.add_argument("--pin",required=True)
        if action in ("init","run"):
            q.add_argument("--cli",required=True,type=Path)
        if action!="run":
            q.add_argument("--tokenizer",required=True,type=Path)
        else:
            q.add_argument("--index",required=True,type=int,choices=range(9))
        if action=="seal":
            q.add_argument("--out",required=True,type=Path)
        if action=="replay":
            q.add_argument("--partial",action="store_true")
            q.add_argument("--evidence")
    a = p.parse_args()
    os.umask(0o077)
    if a.action=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        a.tokenizer = model/"tokenizer.json"
    study = Study(a.tokenizer,a.keys)
    if a.action in ("init","run"):
        paths = dict(k32=a.cli.absolute())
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
        print(json.dumps(result,allow_nan=False,sort_keys=True,indent=2))
    if result["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Tail-value audit rejected. Check key negative, pins, source and observations.") from None
