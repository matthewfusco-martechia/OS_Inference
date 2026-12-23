"""Pin an attention candidate before measuring it on the four new documents.
Run from qwen on the isolated M4. Each process owns the existing inference lock.
"""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
cfg=runpy.run_path(str(here/"confirm.py"))
p=cfg["p"]
check=p["check"]
out=p["out"]
check(p["campaign"]=="attention2","Only for the attention follow-up")
prior={8192:"dayj:attnrectc:1536",32704:"dayf:attnlean:1536"}
ref="ref:original:0"

def publish(bucket,f):
    subprocess.run(["aws","s3","cp","--only-show-errors",str(f),
                    f"s3://{bucket}/results/attention2/{f.name}"],check=True,timeout=35)

def pin(bucket,n,selected):
    register=out/f"plan-{n}.json"
    data=dict(n=n,seed=8632417,methods=[],sha_by_mode={},metal={},order=[])
    for spec in (ref,prior[n],selected):
        a,b=[p["config"](f"{n}:{k}:0:{spec}") for k in ("holdout","audit")]
        name=a["mode"]
        check(name not in data["methods"] and name==b["mode"],"Methods must differ")
        data["methods"].append(name)
        data["sha_by_mode"][name]=[p["base"].sha(p["binary"](s)) for s in (a,b)]
        data["metal"][name]=p["shaders"](a)
        check(data["metal"][name]==p["shaders"](b),"Audit has different shaders")
        if spec==selected:
            check(a["prefill"].startswith("attn"),"Missing attention kernel")
            tune=out/(p["config"](f"{n}:tune:0:{selected}")["id"]+".json")
            trial=json.loads(tune.read_text())
            check(trial.get("agrees") and trial["ok"] and trial["metal_sha256"]==data["metal"][name]
                  and trial["binary_sha256"]==data["sha_by_mode"][name][0],"No passing screening trial")
    # The first dictionary control and previous optimized run were started
    # before candidate selection. Use counterbalanced orders on later pairs.
    data["order"]=[[0,1,2],[2,1,0],[1,2,0],[0,2,1]]
    if register.exists():
        check(json.loads(register.read_text())==data,"Plan changed")
    else:
        check(not any(out.glob(f"holdout-*-{n}-{data['methods'][2]}.json")),"Candidate already measured")
        p["base"].atomic(register,data)
    publish(bucket,register)
    return data

def confirm(bucket,n,selected):
    data=pin(bucket,n,selected)
    specs=[ref,prior[n],selected]
    for spec in specs[1:]:
        r=cfg["ensure"](bucket,f"{n}:audit:0:{spec}")
        check(r.get("agrees") and r["active_bytes"]==n*40*8*144,"Invalid cache")
    for i,order in enumerate(data["order"]):
        group={}
        for j in order:
            check(time.time()+950<p["deadline"],"Finishing before release")
            r=cfg["ensure"](bucket,f"{n}:holdout:{i}:{specs[j]}")
            name=data["methods"][j]
            check(r["mode"]==name and r["binary_sha256"]==data["sha_by_mode"][name][0]
                  and r["metal_sha256"]==data["metal"][name],"Changed method")
            group[j]=r
        a=group[0]
        for r in group.values():
            check(all(a[k]==r[k] for k in p["keys"]+("answer","token_ids","correct_positions","exact_answer"))
                  and r["samples"]>=10 and r["swapouts_pages"]==r["reused_tokens"]==0,"Failed pair")
        print(n,a["task"],[round(group[j]["ttft_s"],3) for j in range(3)],"all predictions equal",
              a["prediction_count"],"exact",a["exact_answer"],flush=True)

if __name__=="__main__":
    bucket,n,selected=sys.argv[1:]
    confirm(bucket,int(n),selected)
