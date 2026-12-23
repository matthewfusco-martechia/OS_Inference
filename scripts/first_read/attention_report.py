"""Rebuild and verify the AWS attention comparison from archived records only."""
import json
from math import isclose
from pathlib import Path
import runpy
from statistics import mean
import sys

here=Path(__file__).resolve().parent
verify=runpy.run_path(str(here/"verify_final.py"))
compare=runpy.run_path(str(here/"summarize.py"))["compare"]
require=verify["require"]
previous={8192:"dayj-attnrectc-1536",32704:"dayf-attnlean-1536"}
read=lambda f:json.loads(f.read_text())

def write(dest,obj):
    dest.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")

def validate(rows,controls,plans):
    past=controls["trials"]
    pinned=controls["plan"]
    result=compare(rows,past,pinned,previous)
    require(not result["unpaired"],"Unpaired records")
    sections={}
    for plan in plans:
        n=plan["n"]
        require(n in previous and str(n) not in sections and plan["seed"]==8632417,"Plan mismatch")
        base,prior,candidate=plan["methods"]
        require(base=="original" and prior==previous[n] and
                plan["sha_by_mode"][base]==pinned["sha_by_mode"][base],"Control changed")
        require(plan["order"]==[[0,1,2],[2,1,0],[1,2,0],[0,2,1]],"Changed order")
        primary=[r for r in rows if r["n"]==n and r["phase"] in ("holdout","audit")
                 and (r["mode"] in plan["methods"] or r["phase"]=="holdout")]
        for r in primary:
            name=r["mode"]
            require(r["ok"] and name in plan["methods"] and r["metal_sha256"]==plan["metal"][name]
                    and r["binary_sha256"]==plan["sha_by_mode"][name][int(r["phase"]=="audit")],
                    "Unregistered record")
        for i,order in enumerate(plan["order"]):
            group=sorted((r for r in primary if r["block"]==f"holdout-{i:02}-{n}"),
                         key=lambda r:r["created_unix"])
            require([r["mode"] for r in group]==[plan["methods"][j] for j in order],"Order mismatch")
        stats=verify["verify_cases"](primary,past,plan,[(n,prior,candidate)],plan["seed"])[str(n)]
        triples=[t for t in result["three_way"] if t["length"]==n and t["mode"]==candidate]
        require(len(triples)==4 and all(t["all_equal"] for t in triples),"Incomplete match")
        for name in (prior,candidate):
            row=next(r for r in result["summary"] if r["mode"]==name and r["length"]==n and r["phase"]=="holdout")
            require(row["eligible"] and row["tested"]==row["matched"]==1024
                    and row["paired"]==4 and row["exact"]==stats["exact"],"Failed quality check")
        require(isclose(stats["wait_saved_pct"],row["saving_pct"]) and
                isclose(stats["ttft_s"][1],row["prior_wait"]),"Different paired results")
        stats.update(over30=row["wins30"],end_to_end_s=[mean(t["elapsed"][i] for t in triples) for i in range(3)])
        sections[str(n)]=stats
    require(set(sections)=={"8192","32704"},"Missing length")
    return sections,result

def markdown(sections,summary):
    lines=["# Long-context attention on the AWS M4","",
           "Qwen3-14B 4-bit, 4-bit key/value cache, 4× YaRN, standard decoder. Each request starts with prepared token IDs in a fresh session. No prompt reuse. Startup, tokenization and networking are outside the timer.","",
           "Each row compares the original engine, the previous optimized build and the new candidate on the same document. Time is in seconds. Peak is the highest sampled process memory estimate in GiB, including mapped model pages.",""]
    for n,stats in sections.items():
        a,b,c=stats["ttft_s"]
        p,q,r=stats["peak_gib"]
        lines.extend([f"## {int(n):,} tokens","",
            " / ".join(stats["methods"]),"",
            "| Input | Original | Previous | Candidate | Saved vs original | Peak GiB, all three | Exact answer |",
            "|---|---:|---:|---:|---:|---:|---|"])
        fmt=lambda xs:" / ".join(f"{x:.2f}" for x in xs)
        for t in stats["details"]:
            x,y,z=t["ttft_s"]
            lines.append(f'| {t["task"]} | {x:.3f} | {y:.3f} | {z:.3f} | {100*(1-z/x):.2f}% | {fmt(t["peaks_gib"])} | {"Yes" if t["exact"] else "No"} |')
        lines += [f'| Mean time and highest peak | {a:.3f} | {b:.3f} | {c:.3f} | {stats["wait_saved_pct"]:.2f}% | {p:.2f} / {q:.2f} / {r:.2f} | {stats["exact"]}/4 |',"",
            f'The 30% threshold for the mean was {a*.70:.3f} s. Using each document’s own original time, the candidate saved more than 30% on {stats["over30"]}/4 inputs. It was faster than the previous optimized build on {stats["faster_than_prior"]}/4. Mean times through 256 predictions were {fmt(stats["end_to_end_s"])} s. Median decode rates were {fmt(stats["median_tps"])} tokens/s.',"",
            f'All {stats["predictions"]:,} predictions agreed, counting forced tokens after the stop marker. Visible answers also matched. The separate routing audit matched 64 more predictions and a digest of {stats["cache_bytes"]:,} active cache bytes. It contributes no timing data.',""]
    lines+=["Four documents at each length give a narrow comparison. Agreement includes the original engine’s errors. It does not establish accuracy on unseen tasks. Sampled memory can miss brief spikes.","",
            "## Exploratory runs","",
            "These single-input screenings use 64 predictions. Each percentage is relative to a separate pinned original on that screening input. Only the four-document comparisons above determine the result.","",
            "| Tokens | Configuration | Input count | Mean seconds | Saved | Peak GiB | Predictions matched |",
            "|---:|---|---:|---:|---:|---:|---:|"]
    for r in summary["summary"]:
        if r["phase"]=="tune":
            lines.append(f'| {r["length"]} | {r["mode"]} | {r["paired"]} | {r["ttft_s"]:.3f} | {r["saving_pct"]:.2f}% | {r["peak"]:.2f} | {r["matched"]}/{r["tested"]} |')
    if summary["errors"]:
        lines+=["","Failed or incomplete runs excluded from timing",*["- "+name for name in summary["errors"]]]
    return "\n".join(lines)+"\n"

def collect(folder):
    night=folder.parent/"night1"
    old=read(night/"trials.json")
    controls=dict(plan=dict(sha_by_mode=read(night/"plan.json")["sha_by_mode"]),
                  trials=[r for r in old if r["mode"]=="original" and r["phase"] in ("audit","tune")])
    rows=[read(f) for f in sorted(folder.glob("*.json")) if f.name.startswith(("tune-","audit-","holdout-"))]
    write(folder/"controls.json",controls)
    write(folder/"trials.json",rows)
    write(folder/"plans.json",[read(folder/f"plan-{n}.json") for n in previous])
    write(folder/"profiles.json",[read(f) for f in sorted(folder.glob("profile-*.json"))])

if __name__=="__main__":
    folder=Path(sys.argv[1])
    if sys.argv[2:]==["--collect"]:
        collect(folder)
    rows,controls,plans=[read(folder/name) for name in ("trials.json","controls.json","plans.json")]
    sections,summary=validate(rows,controls,plans)
    write(folder/"verified.json",sections)
    write(folder/"summary.json",summary)
    (folder/"report.md").write_text(markdown(sections,summary))
    for n,stats in sections.items():
        print(n,{k:v for k,v in stats.items() if k not in ("details","digest")})
