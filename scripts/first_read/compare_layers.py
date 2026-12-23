"""Compare matched layer probes. These are diagnostics, never first-token times."""
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import sys

variants = {
    "before": "dayp-attnclip-768-6-before",
    "memory": "daymem-attnclip-768-6",
    "speed": "dayspeed-attnspeed-768-6",
    "both with shared weights": "daymix-attnspeedw-768-6",
    "speed with shared weights": "dayspeed-attnspeedw-768-6",
    "both": "daymix-attnspeed-768-6",
    "after": "dayp-attnclip-768-6-after",
}

def check(valid,why):
    if not valid:
        raise ValueError(why)

def compare(rows):
    out={}
    controls=[]
    bins={}
    first=rows[0]
    check([r["name"] for r in rows]==[f"profile-{v}.json" for v in variants.values()],
          "Missing or reordered profile")
    for label,r in zip(variants,rows):
        build=r["name"].split("-")[1]
        binary=r["binary_sha256"]
        check(re.fullmatch("[a-f0-9]{64}",binary) and bins.setdefault(build,binary)==binary,
              "Changed build")
        check(r["swapouts_pages"]==0 and r["measured_layers"]==5 and len(r["rows"])==6,
              "Missing layers or swap")
        for k in ("prompt_sha256","metal_sha256"):
            check(first[k]==r[k],"Incompatible "+k)
        columns=set(first["median"])
        check(set(r["median"])==columns and "total" in columns, "Changed measurement stages")
        for layer in r["rows"]:
            check(set(layer)==columns, "Missing layer stages")
            check(all(math.isfinite(v) and v>=0 for v in layer.values()),"Invalid timing")
            check(math.isclose(sum(v for k,v in layer.items() if k!="total"),layer["total"],
                               abs_tol=0.0001),"Layer intervals do not sum to elapsed time")
        measured=[layer["total"] for layer in r["rows"][1:]]
        for k in columns:
            check(round(median(layer[k] for layer in r["rows"][1:]),2)==r["median"][k],
                  "Error in layer median for "+k)
        stages=r["per_stage_peak_mlx_bytes"]
        check(set(stages)==(columns-{"total"})|{"start"}, "Missing memory stages")
        for v in stages.values():
            check(all(type(x) is int and x>=0 for x in v.values()), "Bad stage counters")
            check(max(v["active"],v["cached"])<=v["combined"]<=v["active"]+v["cached"],
                  "Inconsistent combined memory")
        check(max(v["active"] for v in stages.values())==r["max_active"],"Peak mismatch")
        check(max(v["cached"] for v in stages.values())==r["max_retained"],"Cache mismatch")
        peak=max(stages,key=lambda k:stages[k]["combined"])
        record=dict(variant=label,build=variants[label],median_ms=median(measured),
                    layers_ms=measured,active_gib=r["max_active"]/2**30,
                    combined_gib=stages[peak]["combined"]/2**30,stage=peak)
        out[label]=record
        if label in ("before","after"):
            controls.append(record)
    reference=mean(c["median_ms"] for c in controls)
    memory=mean(c["combined_gib"] for c in controls)
    for name,r in out.items():
        r["delta_pct"]=100*(1-r["median_ms"]/reference)
        r["saved_gib"]=memory-r["combined_gib"]
    return out

def render(results):
    lines=["# Isolated 32K layer measurements","",
        "Each run used the same prepared logbook input, the same 768 MiB allocator cache setting and the same Metal source digests. A fresh process stopped after six complete layers. The first layer is excluded from the timing median. The two control medians bracket the candidate runs. Percentages use their mean.","",
        "| Variant | Median ms per layer | Time saved | MLX active GiB | Active + cached GiB | Highest stage |",
        "|---|---:|---:|---:|---:|---|"]
    for name,r in results.items():
        change = f'{r["delta_pct"]:+.2f}%' if abs(r["delta_pct"])>=0.005 else "0.00%"
        lines.append(f'| {name} | {r["median_ms"]:.2f} | {change} | {r["active_gib"]:.3f} | {r["combined_gib"]:.3f} | {r["stage"]} |')
    lines+=["","Memory measurements are maxima at stage boundaries across the six layers. Active and combined maxima can occur at different stages. MLX counters omit some native allocations and differ from the sampled process memory in the full-document tests.","",
        "The probes stop before inference completes. They cannot establish first-token latency, full-document memory use or output agreement."]
    return "\n".join(lines)+"\n"

if __name__=="__main__":
    folder=Path(sys.argv[1])
    read=lambda f:json.loads(f.read_text())
    if sys.argv[2:]==["--collect"]:
        records=[read(folder/f"profile-{v}.json") for v in variants.values()]
        (folder/"profiles.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
    results=compare(read(folder/"profiles.json"))
    (folder/"layers.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    text=render(results)
    (folder/"layers.md").write_text(text)
    print(text)
