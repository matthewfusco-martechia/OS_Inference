"""Separate instrumented pass. Direct the worker's stderr to a local M4 trace."""
from collections import defaultdict
import json
from pathlib import Path
import runpy
from statistics import mean
import subprocess
import sys

directory = Path(__file__).resolve().parent
pilot = runpy.run_path(str(directory/"paired.py"))
out = pilot["out"]
job = pilot["config"]("8192:tune:0:"+sys.argv[1]+":trace:"+sys.argv[2])
target = out/(job["id"]+".trace")
with target.open("x") as stream:
    subprocess.run([sys.executable, "-I","-B","-S",str(directory/"paired.py"),"trial",json.dumps(job)],
                   check=True,stderr=stream,timeout=180)
rows = defaultdict(list)
for line in target.read_text().splitlines():
    parts=line.split()
    if len(parts)==7 and parts[0].endswith("_proj"):
        role,m,t0,t1,t2,active,cache=parts
        rows[role].append([int(n)/1e6 for n in (t0,t1,t2,active,cache)])
if len(rows)!=5 or any(len(v)!=39 for v in rows.values()):
    raise ValueError("Missing projections")
stats={}
for role, data in rows.items():
    stats[role]=dict(zip(("preparation_ms","cpu_ms","exposed_gpu_ms","active_MB","cached_MB"),
                         (round(mean(numbers),3) for numbers in zip(*data))))
record = json.loads((out/"raw"/(job["id"]+".compact")).read_text())
if not pilot["base"].matches({**job,**record},pilot["reference"](job)):
    raise ValueError("Divergent trace")
stats["instrumented_total_s"]=record["ttft_s"]
stats["cache_mib"]=job["cache_mib"]
stats["binary_sha256"]=record["binary_sha256"]
print(json.dumps(stats,indent=2))
(out/(job["id"]+".profile")).write_text(json.dumps(stats,indent=2)+"\n")
