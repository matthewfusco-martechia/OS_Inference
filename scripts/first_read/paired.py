"""Run paired M4 prompt trials from the prepared qwen folder. AWS only.
A job argument is length:phase:index:build:strategy:cache_mib. The same first
three fields always generate the same input regardless of the chosen build.
"""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

root = Path.cwd().parent
name = Path(__file__).resolve().parent.name
campaign = name if name in ("attention2","attention3") else "day1"
out = root / "results" / campaign
runner = root / "pbench/fastnight2/run_night.py"
spec = importlib.util.spec_from_file_location("frozen", runner)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
check = base.require
check(base.sha(runner) == "566684444179bddc689045995e658020bcbba54ff55c58e2a03326b00940701a", "Changed runner")
base.OUT = out
base.__file__ = str(Path(__file__).resolve())  # the frozen launcher re-enters this wrapper for a trial
baseline = base.executable
deadline = 1798041600  # Original experiment closes at 16:00 UTC on Dec 23.
if campaign in ("attention2","attention3"):
    deadline = 1798070340  # 23:59 UTC. Separate deadline for the approved extension.
night = root / "results/night1"
pinned = json.loads((night / "plan.json").read_text())["sha_by_mode"]
tasks = ("dictionary", "logbook", "program", "routing")
keys = ("n", "seed", "phase", "task", "prompt_sha256", "record_positions", "mlx_revision",
        "cache_allocated_bytes", "expected", "prediction_count")

def config(arg):
    length, phase, idx, build, style, cache = arg.split(":")
    n, i, cap = int(length), int(idx), int(cache)
    check(n in (8192,32704) and phase in ("audit", "tune", "holdout"), "Bad phase")
    check(0 <= i < 40 and 0 <= cap <= 4096, "Bad trial")
    check(re.fullmatch(r"ref|night2|freshg2|day[a-z0-9]+",build) and re.fullmatch(r"[a-z0-9]+",style), "Bad build")
    if build in ("ref", "night2", "freshg2"):
        check(style == {"ref":"original","night2":"history","freshg2":"grouped"}[build] and cap == 0,
              "Changed control")
    if phase == "audit":
        task, seed = "routing", 827401+n
    elif phase == "tune":
        task, seed = ("logbook","dictionary")[i%2], 902033+n+101*i
    else:
        seed0={"day1":5000161,"attention2":8632417,"attention3":9418373}[campaign]
        task, seed = tasks[i%len(tasks)], seed0+n+193*i
    block = f"{phase}-{i:02}-{n}"
    mode = style if build in ("ref","freshg2","night2") else f"{build}-{style}-{cap}"
    return dict(id=f"{block}-{mode}", block=block, phase=phase, n=n, task=task, seed=seed,
                mode=mode, prefill=style, decoder="standard", build=build, cache_mib=cap)

def binary(s):
    diag = s["phase"] == "audit"
    if s["build"] in ("ref","freshg2","night2"):
        path = baseline(s["prefill"],diag)
        check(base.sha(path)==pinned[s["prefill"]][int(diag)], "Different control")
        return path
    return root / "pbench" / (s["build"]+("diag" if diag else "")) / "oscilla"

def shaders(s):
    if not s["prefill"].startswith("attn"):
        return {}
    folder=binary(s).parent
    expected={name:digest for digest,name in (item.split() for item in
              (folder/"kernels.sha256").read_text().splitlines())}
    check(set(expected)=={"attention.h","attention.inc","gemm.h"}, "Missing Metal sources")
    check(all(base.sha(folder/name)==digest for name,digest in expected.items()), "Changed Metal source")
    return expected

def worker(s):
    path = binary(s)
    check(not os.environ.get("OS_LAYER_PROBE"),"A timing probe cannot produce a paired result")
    base.executable = lambda mode, audit: path
    os.environ["OS_DAY_PLAN"] = s["prefill"]
    os.environ["OS_DAY_CACHE"] = str(s["cache_mib"])
    base.worker(s)

def reference(s):
    if s["mode"] == "original":
        return None
    if s["phase"] in ("tune","audit"):
        controls = json.loads((night/"trials.json").read_text())
        a = next(x for x in controls if x["phase"]==s["phase"] and x["mode"]=="original"
                 and x["n"]==s["n"] and x["seed"]==s["seed"] and x["task"]==s["task"])
    else:
        path = out/(s["block"]+"-original.json")
        if not path.exists():
            return None
        a = json.loads(path.read_text())
    check(a["ok"] and a["binary_sha256"]==pinned["original"][int(s["phase"]=="audit")], "Invalid reference")
    return a

def save(row, bucket):
    dest = out/(row["id"]+".json")
    base.atomic(dest,row)
    base.subprocess.run(["aws","s3","cp","--only-show-errors",str(dest),
                         f"s3://{bucket}/results/{campaign}/{dest.name}"], timeout=35, check=True)

def run(bucket, jobs):
    check(re.fullmatch(r"oslo-m4-[a-z0-9-]+-artifacts-[a-z0-9-]+",bucket),"Unexpected bucket")
    check(os.environ.get("OSCILLA_MODEL_DIR")==str(Path("profile").absolute()),"Use prepared profile")
    (out/"raw").mkdir(exist_ok=True,parents=True)
    for arg in jobs:
        s = config(arg)
        check(not (out/"STOP").exists(), "Stop requested")
        check(shutil.disk_usage(out).free >= 6*2**30,"Free space below safety margin")
        check(time.time()+950 < deadline,"Too close to deadline")
        check(not (out/(s["id"]+".json")).exists(),"Trial already recorded")
        a = reference(s)
        digest = base.sha(binary(s))
        shader_digests = shaders(s)
        now = time.time()
        print(base.utc(now), s["id"], flush=True)
        base.atomic(out/"active.json",dict(started=base.utc(now), **s))
        try:
            row = dict(s, **base.run_child(s), ok=True)
            check(row["binary_sha256"]==digest,"Changed executable")
            check(shaders(s)==shader_digests, "Changed shader")
            row["metal_sha256"]=shader_digests
            raw = json.loads((out/"raw"/(s["id"]+".json")).read_text())
            row.update(lifetime_peak=raw.get("phys_footprint_peak_bytes"),
                       samples=sum(bool(t["process"]) for t in raw["samples"]))
            check(row["samples"]>=10, "Insufficient process samples")
            if a:
                check(all(a[k]==row[k] for k in keys), "Unmatched input or cache")
                row.update(agrees=base.matches(row,a) and row["exact_answer"]==a["exact_answer"],
                           ref_id=a["id"], ref_ttft=a["ttft_s"], ref_peak=a["peak_gib"],
                           saving_pct=100*(1-row["ttft_s"]/a["ttft_s"]))
        except Exception as err:
            row = dict(s,ok=False,error=str(err)[:270])
        row["seconds"]=time.time()-now
        save(row,bucket)
        base.atomic(out/"active.json",{})
        print({k:row.get(k) for k in ("id","ok","ttft_s","saving_pct","peak_gib","agrees","error")},flush=True)
        check(row["ok"] and row.get("agrees",True), "Trial failed or diverged")

if __name__=="__main__":
    if sys.argv[1]=="trial":
        worker(json.loads(sys.argv[2]))
    else:
        run(sys.argv[1],sys.argv[2:])
