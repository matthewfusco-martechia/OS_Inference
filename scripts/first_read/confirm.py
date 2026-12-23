"""Verify a pre-selected M4 mode against the frozen audit and new controls.
Launch under the inference lock after all screening jobs finish. Each worker
is bounded by paired.py and the outer timeout. Every completed pair is retained.
"""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
p=runpy.run_path(str(here/"paired.py"))
s=runpy.run_path(str(here/"summarize.py"))
out=p["out"]
past=json.loads((p["night"]/"trials.json").read_text())
plan=json.loads((p["night"]/"plan.json").read_text())

def publish(bucket):
    subprocess.run([sys.executable,"-I","-B","-S",str(here/"summarize.py"),str(out)],
                   stdout=subprocess.DEVNULL,check=True,timeout=20)
    for key in ("report.md","trials.json","summary.json"):
        subprocess.run(["aws","s3","cp","--only-show-errors",str(out/key),
                        f"s3://{bucket}/results/day1/{key}"],check=True,timeout=35)

def ensure(bucket,job):
    spec=p["config"](job)
    dest=out/(spec["id"]+".json")
    if not dest.exists():
        p["run"](bucket,[job])
    record = json.loads(dest.read_text())
    p["check"](record["ok"] and record.get("agrees",True) and
               p["base"].sha(p["binary"](spec))==record["binary_sha256"] and
               p["shaders"](spec)==record.get("metal_sha256",{}), "Invalid saved trial")
    return record

def confirm(bucket,n,strategy,count):
    make=lambda phase,index,mode:f"{n}:{phase}:{index}:{mode}"
    audit=ensure(bucket,make("audit",0,strategy))
    p["check"](audit.get("agrees") and audit["active_bytes"]==n*40*8*144,"No validated cache baseline")
    for idx in range(count):
        if time.time()+950>=p["deadline"]:
            raise SystemExit("Stopping ahead of the release guard.")
        order=["ref:original:0",strategy]
        if idx%2:
            order.reverse()
        for mode in order:
            ensure(bucket,make("holdout",idx,mode))
        files=[f for f in out.glob("*.json") if f.name.startswith(("audit-","holdout-","tune-"))]
        result=s["compare"]([json.loads(f.read_text()) for f in files],past,plan)
        row=next(r for r in result["summary"] if r["phase"]=="holdout"
                 and r["mode"]==audit["mode"] and r["length"]==n)
        p["check"](row["eligible"] and row["matched"]==row["tested"] and
                   row["exact"]==row["exact_ref"],"Excluding candidate after a failed comparison")
        print("Paired",row["mode"],row["length"],row["paired"],round(row["saving_pct"],3),
              round(row["peak"],3),row["matched"],row["exact"],flush=True)
        publish(bucket)

if __name__=="__main__":
    bucket,n,mode,count = sys.argv[1:]
    p["check"](int(n) in (8192,32704) and 1<=int(count)<=16 and mode.startswith("day"),"Bad request")
    try:
        confirm(bucket,int(n),mode,int(count))
    except BaseException:
        publish(bucket)
        raise
