"""One fresh sham V-only triplet. Every action replays all three precursor studies."""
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
STAGER = "376da1678d7019a37b6fda8ebe13da097c397a7cb887e7aa52e18a782c7358e6"
STAGE = "20254fc8c47df66182859d6e630a56911f162d333483b6dade9ce156090e38c6"
path = HERE/"stage.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=STAGER:
    raise ValueError("unrecognized older-value stage")
S = runpy.run_path(str(path))
G,K,TAGS = (S[k] for k in ("G","K","TAGS"))
O,E,L,R,g,bind,read,write,parse,encode,digest,check = (K[k] for k in
    ("O","E","L","R","g","bind","read","write","parse","encode","digest","check"))
inputs = bind(E["inputs"],V={"STAGE":STAGE})


def proof(paths, old):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"binary")
    stage = parse(read(cli.parent/"stage.json",STAGE))
    check(stage["profile"]=="older-values-k32" and stage["older_key_stage"]==K["STAGE"]
          and stage["prompts"]=={"32704/sham":R["PROMPT"]} and stage["layers"]==R["LAYERS"]
          and stage["plane"]=="value" and stage["value_interval"]==[0,R["ROWS"]]
          and stage["tags"]==TAGS and stage["kv_group_size"]==O["WIDTH"]["k32"],"source identity")
    for name,pin in (("stage.py",STAGER),("gate.py",S["GATE"])):
        check(stage["generator"]["ProjectOlderValues/"+name]==pin,"generator drift")
        read(HERE/name,pin)
    for name,pin in stage["output"].items():
        O["stage"]["read"](cli.parent/name,pin)
    check(read(cli.parent/"build-inputs.json")==inputs(old["objects"]),"release object drift")
    return {"k32":digest(cli.read_bytes())}


def normalized(row, job):
    """Bind a distinct V64 witness before applying the frozen common receipt checks."""
    check(type(row.get("older_values")) is dict and "older_keys" not in row,"wrong plane")
    marker = dict(row["older_values"])
    same = {k:marker.pop(k,None) for k in ("schema","plane","group_size","tag")}
    check(R["same"](same,dict(schema=2,plane="value",group_size=64,tag=TAGS[job["mode"]]))
          and marker["mode"]==job["mode"],"V64 marker")
    result = row.copy()
    del result["older_values"]
    result["older_keys"] = dict(marker,schema=1)
    return result


class Study(K["Study"]):
    def __init__(self,tokenizer,keys,values,older):
        source, receipt, end = G["admit"](tokenizer,keys,values,older)
        self.__dict__.update(vars(source))
        self.older,self.after,self.controls = receipt,end,{}

    def plan(self,binaries):
        old = super().plan(binaries)
        check(binaries["k32"]!=self.older["binary"],"older-key binary reused")
        return dict(old,study="older-values",runner=digest(read(HERE/"study.py")),gate=S["GATE"],
                    key_runner=G["RUNNER"],stager=STAGER,stage=STAGE,plane="value",tags=TAGS,
                    older=self.older,parent_pin=self.older["pin"],parent_evidence=self.older["evidence"],
                    build_inputs=digest(inputs(self.old["objects"])))

    def response(self,row,job):
        return super().response(normalized(row,job),job)

    def describe(self,job,row,proc):
        out = super().describe(job,normalized(row,job),proc)
        state, mode = out["state"], job["mode"]
        if mode!="bf16" and state["cut_sha256"]!=self.older["cut"]:
            out["failures"].append("parent_cut_drift")
        if mode!="reference" and (state["sidecar_sha256"]==self.older["sidecar"]
                or state["inputs_sha256"]==self.older["inputs"]
                or state["samples_sha256"] in self.older["samples"]):
            out["failures"].append("older_key_witness_reused")
        return dict(out,plane="value",tag=TAGS[mode])

    def replay(self,root,pin,evidence=None,partial=False):
        r = super().replay(root,pin,evidence,partial)
        return dict(r,stage=STAGE,study="older-values",plane="value",values=self.values,
                    older=self.older,parent_pin=self.older["pin"],parent_evidence=self.older["evidence"],
                    disposition=G["disposition"](r),parent_disposition="scored_negative")


def selector(env):
    options = dict(env)
    mode = options.pop("OS_LAYER_HISTORY",None)
    check(mode in TAGS and options.get("OS_REQUIRE_POWER")=="1"
          and not {"OS_EARLY_KEYS","OS_TAIL_VALUES","OS_OLDER_KEYS","OS_OLDER_VALUES",
                   "OS_QUESTION_PRECISION"} & options.keys(),"ambiguous mode")
    return dict(options,OS_OLDER_VALUES=mode)


def invoke(command,*,env,**kwargs):
    return subprocess.Popen(command,env=selector(env),**kwargs)


proxy = SimpleNamespace(Popen=invoke,DEVNULL=subprocess.DEVNULL,SubprocessError=subprocess.SubprocessError,
                        TimeoutExpired=subprocess.TimeoutExpired)
capture = bind(L["capture"],SCHEDULE=R["SCHEDULE"],subprocess=proxy)
run = bind(O["run"],SCHEDULE=R["SCHEDULE"],proof=proof,g=dict(g,capture=capture),FAILURES=L["CODES"])


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    for action in ("init","run","replay","seal"):
        p = actions.add_parser(action)
        p.add_argument("folder",type=Path)
        G["parents"](p)
        if action!="init":
            p.add_argument("--pin",required=True)
        if action in ("init","run"):
            p.add_argument("--cli",type=Path,required=True)
        if action=="run":
            p.add_argument("--index",type=int,required=True,choices=range(3))
        if action=="seal":
            p.add_argument("--out",type=Path,required=True)
        if action=="replay":
            opt=p.add_mutually_exclusive_group(required=True)
            opt.add_argument("--partial",action="store_true")
            opt.add_argument("--evidence")
    a = parser.parse_args()
    os.umask(0o077)
    if a.action=="run":
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        check(a.tokenizer.resolve(strict=True)==(model/"tokenizer.json").resolve(strict=True),"tokenizer")
    study = Study(a.tokenizer,a.keys,a.values,a.older)
    if a.action in ("init","run"):
        paths = {"k32":a.cli.absolute()}
    if a.action=="init":
        raw = encode(study.plan(proof(paths,study.old)))
        a.folder.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(a.folder/"plan.json",raw)
        print(digest(raw))
        return
    if a.action=="run":
        r = run(study,a.folder,a.pin,a.index,paths,model)
        print(json.dumps(dict(index=a.index,failures=r["failures"],pending=r["pending"])))
    else:
        r = (study.seal(a.folder,a.pin,a.out) if a.action=="seal"
             else study.replay(a.folder,a.pin,a.evidence,a.partial))
        print(json.dumps(r,sort_keys=True,allow_nan=False,indent=2))
    if r["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Older-value pilot rejected. Check the three external seals and the stage.") from None
