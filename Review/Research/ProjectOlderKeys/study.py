"""One single-use sham triplet. Only the explicit run action starts a child."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
REVIEW = "882e627eaadd25345bec179a6c5d2834231a1211b4b8d79166fb044d8ce59f1d"
QUESTION = "496717e969662a820c5dbe88c7c6a52a37b76c4fd6e8a98f55a787aed975198d"
STAGER = "09c7aa50393ec89d38bfe100a0d17dd78996392d5937094a36a726c7ac5f0f19"
SWIFT = "be67a9b8c14079b75a341e0c9d0a49f6f8646b5e907cb84de2f1b5ddcfbfaa40"
STAGE = "1c6217d17e00c4378c6d0b88bf14ec1c3b569c36627be538e4d2e9ec5214f25f"
for file,pin in (("stage.py",STAGER),("Older.swift.in",SWIFT),("review.py",REVIEW)):
    p = HERE/file
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed older-key source")
R = runpy.run_path(str(HERE/"review.py"))
L,E,O,V,SCHEDULE,N = (R[k] for k in ("L","E","O","V","SCHEDULE","N"))
Q = O["trusted"](HERE.parent/"ProjectQuestionPrecision/study.py",QUESTION)
g,read,parse,digest,check,bind,encode,write = (L[k] for k in
    ("g","read","parse","digest","check","bind","encode","write"))
inputs = bind(E["inputs"],V={"STAGE":STAGE})
base_plan = bind(E["Study"].plan,SCHEDULE=SCHEDULE)
base_replay = bind(E["Study"].replay,SCHEDULE=SCHEDULE)


def proof(paths,old):
    cli = paths["k32"]
    check(cli.name=="oscilla" and cli.resolve()==cli and cli.is_file() and os.access(cli,os.X_OK),"binary")
    stage = parse(read(cli.parent/"stage.json",STAGE))
    check(stage["profile"]=="older-k32" and stage["k32_parent"]==L["BASE"] and
          stage["prompts"]=={"32704/sham":R["PROMPT"]} and stage["modes"]==list(E["MODES"]) and
          stage["layers"]==R["LAYERS"] and stage["key_interval"]==[0,R["ROWS"]] and
          stage["kv_group_size"]==O["WIDTH"]["k32"] and stage["cut"]==R["CUT"],"wrong stage")
    for name,pin in (("stage.py",STAGER),("Older.swift.in",SWIFT)):
        check(stage["generator"]["ProjectOlderKeys/"+name]==pin,"wrong generator")
        read(HERE/name,pin)
    for name,pin in stage["output"].items():
        O["stage"]["read"](cli.parent/name,pin)
    check(read(cli.parent/"build-inputs.json")==inputs(old["objects"]),"release object drift")
    return {"k32":digest(cli.read_bytes())}


def qualify(keys,values,active):
    check((keys["pin"],keys["evidence"])==R["KEY_PINS"] and
          keys["stage"]==V["STAGE"] and values["stage"]==Q["T"]["STAGE"] and
          keys["binary"]!=values["binary"] and keys["pin"]!=values["pin"],"negative lineage")
    for parent in (keys,values):
        check(all(R["stamp"](parent[k]) for k in ("pin","evidence","binary")) and
              "birch_not_recovered" in parent["holds"] and
              all(parent[k]==active[k]["sha256"] for k in ("prefill","final")),"prior state drift")


class Study(L["Study"]):
    def __init__(self,tokenizer,keys,values):
        check(tuple(keys[1:])==R["KEY_PINS"],"early-02 required")
        source = Q["T"]["Study"](tokenizer,keys)
        self.__dict__.update(vars(source))
        self.values,self.after = Q["negative"](source,Path(values[0]),*values[1:])
        self.anchor,self.active = R["anchors"]()
        qualify(self.keys,self.values,self.active)
        self.data = {(N,"sham"):source.data[N,"sham"]}
        check(self.grade(self.anchor)["visible_ids"]==48,"wrong sham anchor")

    def grade(self,ids):
        return O["grade"](self.tok,ids,self.codes,self.orders["sham"])

    def plan(self,binaries):
        qualify(self.keys,self.values,self.active)
        old = base_plan(self,binaries)
        check(binaries["k32"] not in (self.keys["binary"],self.values["binary"]),"reused binary")
        del old["tail"]
        index = old.pop("parent_index")
        return dict(old,study="older-keys",runner=digest(read(HERE/"study.py")),review=REVIEW,
                    reuse=[R["BASE"],QUESTION],stager=STAGER,swift=SWIFT,stage=STAGE,k32_stage=L["BASE"],
                    build_inputs=digest(inputs(self.old["objects"])),order_index=index,
                    order_pin=E["PIN"],order_evidence=E["EVIDENCE"],choice_index=R["CHOICE"],
                    keys=self.keys,values=self.values,parent_pin=self.values["pin"],
                    parent_evidence=self.values["evidence"],layers=R["LAYERS"],cut=R["CUT"],
                    interval=[0,R["ROWS"]],visits=R["VISITS"],max_gpu_pct=15,cap_exclusive=R["LIMIT"],
                    budgets={mode:R["budget"](mode) for mode in E["MODES"]},timeout_s=g["TTL"],
                    required_gains={"sham":["Birch","Elm"]},required_stop_index=55,first_difference=42,
                    require_exact=True,assisted=False,supplied_history=False,halt_on_first_failure=True)

    def response(self,row,job):
        check(R["EXTRAS"]<=row.keys(),"missing proof")
        return O["Study"].response(self,{k:v for k,v in row.items() if k not in R["EXTRAS"]},job)

    def describe(self,job,row,proc):
        mode = job["mode"]
        check((job["name"],mode)==SCHEDULE[job["index"]],"wrong mode")
        ids = row["token_ids"]
        answer,state = self.grade(ids),R["verify"](row,mode)
        check(state["predictions_sha256"]==answer["predictions_sha256"] and
              state["stop_index"]==(answer["visible_ids"] if answer["stop"] is not None else None)
              and state["last_callback_ns"]<=proc["elapsed_s"]*1e9,"callback origin")
        failures = []
        if not proc["sampled_below_12_gib"]:
            failures.append("memory")
        if max(row["resident_bytes"],row["phys_footprint_peak_bytes"],state["mlx_peak_bytes"])>=R["LIMIT"]:
            failures.append("high_water")
        if not R["same"](self.active["prefill"],row["active_kv"]["prefill"]):
            failures.append("archived_prefill_drift")
        out = dict(**answer,mode=mode,state=state,failures=failures,token_ids=ids,
                   callback_ns=row["callback_ns"],ttft_s=row["ttft_s"],first_text_s=row["first_text_s"],
                   differences_vs_anchor=[j for j in range(64) if ids[j]!=self.anchor[j]],
                   samples=proc["samples"],exit_misses=proc["possible_exit_polls"],
                   peak_bytes=proc["sampled_peak_bytes"],resident_bytes=row["resident_bytes"],
                   phys_footprint_peak_bytes=row["phys_footprint_peak_bytes"],elapsed_s=proc["elapsed_s"],
                   before=proc["before"],swapouts=proc["swapouts"],power=proc["power"])
        if mode!="bf16":
            if mode=="reference":
                self.controls = {}
            self.controls[mode] = dict(row,prompt_ids=None,text=None)
            if ids!=self.anchor:
                failures.append("anchor_drift")
            if not R["same"](self.active["final"],row["active_kv"]["final"]):
                failures.append("archived_final_drift")
            if mode=="reference":
                return out
        out["comparison"] = R["contrast"](self.controls["reference"],self.controls["shadow"],row)
        failures.extend(out["comparison"]["state_holds"])
        if mode=="bf16":
            quality = E["decision"]("sham",self.grade(self.anchor),answer)
            if not (answer["exact"] and answer["format_ok"] and answer["correct_positions"]==8 and
                    answer["visible_ids"]==55 and all(quality["changes"][k]["gained"]==["Birch","Elm"]
                                                      for k in ("official","raw_slot"))):
                quality["quality_holds"].append("missing_full_recovery")
            out["quality"] = quality
            failures.extend(quality["quality_holds"])
        return out

    def replay(self,root,pin,evidence=None,partial=False):
        r = base_replay(self,root,pin,evidence,partial)
        return dict(r,stage=STAGE,parent_pin=self.values["pin"],parent_evidence=self.values["evidence"],
                    keys=self.keys,choice_index=R["CHOICE"],order_pin=E["PIN"],order_evidence=E["EVIDENCE"],
                    first_failure=next(iter(r["failures"]),None),assisted=False,supplied_history=False,
                    within_document_review_only=r["complete"],independently_qualified=False)


def invoke(command,*,env,**kwargs):
    env = dict(env)
    mode = env.pop("OS_LAYER_HISTORY")
    check(mode in E["MODES"] and env.get("OS_REQUIRE_POWER")=="1" and "OS_OLDER_KEYS" not in env,"selector")
    return subprocess.Popen(command,env=dict(env,OS_OLDER_KEYS=mode),**kwargs)


proxy = SimpleNamespace(Popen=invoke,DEVNULL=subprocess.DEVNULL,SubprocessError=subprocess.SubprocessError,
                        TimeoutExpired=subprocess.TimeoutExpired)
capture = bind(L["capture"],SCHEDULE=SCHEDULE,subprocess=proxy)
run = bind(O["run"],SCHEDULE=SCHEDULE,proof=proof,g=dict(g,capture=capture),FAILURES=L["CODES"])
# Reuse the exact keys/values CLI. Limit its integer choices and require valid --index in run.
def cli_range(n):
    check(n==9,"parent syntax changed")
    return range(3)


main = bind(Q["main"],__doc__=__doc__,Study=Study,run=run,proof=proof,range=cli_range)
if __name__=="__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Older-key pilot rejected. Check the two sealed negatives, host, proof and pins.") from None
