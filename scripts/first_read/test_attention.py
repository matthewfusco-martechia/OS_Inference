"""Negative tests for the complete three-way attention comparison."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys

api=runpy.run_path(str(Path(__file__).with_name("attention_report.py")))
folder=Path(sys.argv[1])
rows,controls,plans=[api["read"](folder/f) for f in ("trials.json","controls.json","plans.json")]
verify=api["validate"]
verify(rows,controls,plans)

def reject(data,pins=plans):
    try:
        verify(data,controls,pins)
    except ValueError:
        return
    raise AssertionError("Accepted an altered comparison")

for plan in plans:
    n=plan["n"]
    candidate=plan["methods"][2]
    def get(phase):
        return next(i for i,r in enumerate(rows) if r["mode"]==candidate and r["n"]==n and r["phase"]==phase)
    i=get("holdout")
    def edit(index,**change):
        reject(rows[:index]+[dict(rows[index],**change)]+rows[index+1:])
    reject(rows[:i]+rows[i+1:])
    reject(rows+[rows[i]])
    for change in [dict(reused_tokens=1),dict(swapouts_pages=1),dict(samples=0),
                   dict(ttft_s=-1),dict(seed=-1),dict(prompt_sha256="invalid"),
                   dict(exact_answer=not rows[i]["exact_answer"]),dict(answer="modified"),
                   dict(metal_sha256={}),dict(binary_sha256="0"*64),dict(created_unix=-1)]:
        edit(i,**change)
    tokens=rows[i]["token_ids"][:]
    tokens[-1]+=1
    edit(i,token_ids=tokens,tokens_sha256=api["verify"]["digest"](tokens))
    edit(get("audit"),cache_sha256="0"*64)
    edit(get("audit"),active_bytes=128)
    changed=deepcopy(plans)
    bad=next(p for p in changed if p["n"]==n)
    bad["sha_by_mode"][candidate][0]="0"*64
    reject(rows,changed)
    print(n,"accepted complete comparison and rejected missing, duplicate, altered or unregistered measurements")
