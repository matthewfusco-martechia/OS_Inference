"""Bounded per-layer timing. Never used as a TTFT or quality measurement."""
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from statistics import median
from tempfile import TemporaryDirectory
import time
p=runpy.run_path(str(Path(__file__).resolve().with_name("paired.py")))
check=p["check"]
base=p["base"]
out=p["out"]
api=base.benchmark_api()
from tokenizers import Tokenizer
tok=Tokenizer.from_file("profile/tokenizer.json")
bucket=sys.argv[1]
def swap_count():
    text=subprocess.check_output(["/usr/bin/vm_stat"],text=True,timeout=8)
    match=re.search(r"^Swapouts:\s+(\d+)\.",text,re.M)
    check(match is not None,"Missing system swap counter")
    return int(match.group(1))

for args in sys.argv[2:]:
    build,style,cap,layers,*tags=args.split(":")
    check(tags in ([],["before"],["after"]), "Unknown control label")
    n=int(layers)
    check(3<=n<=20 and time.time()+390<p["deadline"],"Probe budget")
    job=p["config"](f"32704:tune:0:{build}:{style}:{cap}")
    binary=p["binary"](job)
    shaders=p["shaders"](job)
    ref=p["reference"](job)
    ids,_=api["prompt"](tok,32704,job["seed"],document=job["task"])
    check(api["compare"]["fingerprint"](ids)==ref["prompt_sha256"],"Unexpected layer probe input")
    suffix="-"+tags[0] if tags else ""
    name=f"profile-{build}-{style}-{cap}-{n}{suffix}.json"
    dest=out/name
    check(not dest.exists() and not (out/"STOP").exists(),"Existing or stopped")
    env=dict(os.environ,OS_LAYER_PROBE=layers,OS_DAY_PLAN=style,OS_DAY_CACHE=cap)
    with TemporaryDirectory() as folder:
        path=Path(folder)/"prompt.json"
        path.write_text(json.dumps(ids))
        swap=swap_count()
        run=subprocess.run([str(binary),"probe",str(path),"--max-tokens","1","--kv-bits","4","--grouped-prefill"],
            capture_output=True,text=True,env=env,timeout=330)
        delta=swap_count()-swap
        check(delta==0,"Swap during layer probe")
    lines=run.stderr.splitlines()
    check("LAYER_PROBE_DONE" in run.stderr,run.stderr[-550:])
    stamps=[line.split() for line in lines if line.startswith("CLOCK ")]
    rows=[]
    for _,label,ns,active,cached in stamps:
        if label=="start":
            rows.append({})
            origin=int(ns)
        else:
            r=rows[-1]
            r[label]=r.get(label,0)+(int(ns)-last)/1e6
            if label=="merge":
                r["total"]=(int(ns)-origin)/1e6
        last=int(ns)
    check(len(rows)==n and all("total" in r for r in rows),"Missing complete layers")
    med={k:round(median(r[k] for r in rows[1:]),2) for k in rows[-1]}
    usage={}
    for _,label,_,active,cached in stamps:
        usage.setdefault(label,[]).append((int(active),int(cached)))
    memory={k:dict(active=max(a for a,b in pairs),cached=max(b for a,b in pairs),
                   combined=max(a+b for a,b in pairs)) for k,pairs in usage.items()}
    result=dict(measure="isolated layer durations in ms",name=name,measured_layers=n-1,median=med,
        prompt_sha256=ref["prompt_sha256"],swapouts_pages=delta,
        per_stage_peak_mlx_bytes=memory,
        rows=rows,max_active=max(int(x[3]) for x in stamps),max_retained=max(int(x[4]) for x in stamps),
        binary_sha256=base.sha(binary),metal_sha256=shaders)
    base.atomic(dest,result)
    print(name,med,flush=True)
    subprocess.run(["aws","s3","cp","--only-show-errors",str(dest),f"s3://{bucket}/results/{p['campaign']}/{name}"],check=True,timeout=35)
