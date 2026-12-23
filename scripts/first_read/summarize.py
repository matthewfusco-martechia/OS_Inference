"""Evaluate generated records in the host's day1 results folder, without inference."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import sys

def require(condition, message):
    if not condition:
        raise ValueError(message)

def compare(rows, past, plan, previous=None):
    trials = [r for r in rows if r.get("ok")]
    errors = [r["id"] for r in rows if not r.get("ok")]
    require(len(rows)==len({r["id"] for r in rows}),"Repeated trial")
    require(len(rows)==len({(r["mode"],r["phase"],r["n"],r["seed"],r["task"]) for r in rows}),
            "Repeated run on the same input")
    rejects = {(r["mode"],r["n"]) for r in rows if not r.get("ok")}
    refs = {(r["phase"],r["n"],r["seed"],r["task"]):r for r in past+trials
            if r["ok"] and r["mode"]=="original" and (r["phase"]!="holdout" or r in trials)}
    bins, sources, audits, results, missing = {}, {}, {}, defaultdict(list), []
    for r in trials:
        n, mode, phase = r["n"], r["mode"], r["phase"]
        build = (r["build"],phase=="audit")
        require(bins.setdefault(build,r["binary_sha256"])==r["binary_sha256"],"Build changed")
        if r.get("prefill","").startswith("attn"):
            shaders=r.get("metal_sha256",{})
            require(set(shaders)=={"gemm.h","attention.h","attention.inc"} and
                    all(len(v)==64 for v in shaders.values()) and
                    sources.setdefault(r["build"],shaders)==shaders,"Metal source mismatch")
        require(n in (8192,32704) and phase in ("audit","tune","holdout"),"Invalid task")
        require(r["prediction_count"]==len(r["token_ids"])==(256 if phase=="holdout" else 64),"Truncated")
        require(r["reused_tokens"]==0 and r["swapouts_pages"]==0 and r["samples"]>=10,"Unusable samples")
        require(0<r["ttft_s"]<=r["first_text_s"] and 0<r["peak_gib"]<24 and r["decode_tps"]>0,"Invalid measurement")
        encoded = json.dumps(r["token_ids"],separators=(",",":")).encode()
        require(hashlib.sha256(encoded).hexdigest()==r["tokens_sha256"],"Token digest differs")
        if mode=="original":
            continue
        a = refs.get((phase,n,r["seed"],r["task"]))
        if not a:
            missing.append(r["id"])
            continue
        require(a["binary_sha256"]==plan["sha_by_mode"]["original"][int(phase=="audit")],"Changed control")
        keys=("prompt_sha256","record_positions","mlx_revision","cache_allocated_bytes",
              "expected","prediction_count","n")
        require(all(r[k]==a[k] for k in keys),"Incompatible reference")
        matches=sum(i==j for i,j in zip(a["token_ids"],r["token_ids"]))
        agree=matches==r["prediction_count"] and all(r[k]==a[k] for k in ("answer","correct_positions","exact_answer"))
        if phase=="audit":
            agree = agree and a["cache_sha256"]==r["cache_sha256"] and r["active_bytes"]==a["active_bytes"]==n*40*8*144
            audits[(mode,n)] = agree
        if not agree:
            rejects.add((mode,n))
        results[(n,phase,mode)].append((a,r,matches))
    for r in trials:
        if r["phase"]=="holdout" and r["mode"]=="original" and not any(
                j["block"]==r["block"] and j["mode"]!="original" for j in trials):
            missing.append(r["id"])
    summary=[]
    for (n,phase,mode), pairs in sorted(results.items()):
        a, b, counts = zip(*pairs)
        avg=lambda rows:mean(r["ttft_s"] for r in rows)
        peak=lambda rows:max(r["peak_gib"] for r in rows)
        decode=lambda rows:median(r["decode_tps"] for r in rows)
        old, new=avg(a),avg(b)
        target=old*0.7
        name=previous[n] if previous else ("history" if n==8192 else "grouped")
        prior=[r for r in (trials if previous else past)
               if r["phase"]=="holdout" and r["n"]==n and r["mode"]==name and r["ok"]]
        require(prior,"Missing prior results")
        prev=prior[0]
        prior_peak=peak(prior)
        audited=audits.get((mode,n),False)
        eligible=audited and (mode,n) not in rejects
        summary.append(dict(length=n,phase=phase,mode=mode,paired=len(pairs),
            ref_s=old,ttft_s=new,delta_s=old-new,saving_pct=100*(old-new)/old,
            limit_s=target,above30=new<target,baseline_peak=peak(a),prior_peak=prior_peak,
            prior_mode=prev["mode"],prior_count=len(prior),prior_wait=avg(prior),
            delta_prior_gib=prior_peak-peak(b),delta_original_gib=peak(a)-peak(b),
            slowest_s=max(r["ttft_s"] for r in b), fastest_s=min(r["ttft_s"] for r in b),
            wins30=sum(y["ttft_s"]<x["ttft_s"]*.70 for x,y,_ in pairs),
            peak=peak(b),lower_than_prior=peak(b)<prior_peak,lower_than_original=peak(b)<peak(a),
            native_ref=decode(a),native=decode(b),matched=sum(counts),
            tested=sum(r["prediction_count"] for r in b),exact_ref=sum(r["exact_answer"] for r in a),
            exact=sum(r["exact_answer"] for r in b),audit=audited,
            rejected=(mode,n) in rejects,eligible=eligible,
            all_above30=all(y["ttft_s"]<x["ttft_s"]*.70 for x,y,_ in pairs),
            inputs=[r["id"] for r in b],reference=[r["id"] for r in a]))
    details=[]
    for group in summary:
        if group["phase"]!="holdout" or not group["mode"].startswith("day") or group["mode"]==group["prior_mode"]:
            continue
        n=group["length"]
        before={r["block"]:r for _,r,_ in results[n,"holdout",group["prior_mode"]]}
        for a,r,matches in results[n,"holdout",group["mode"]]:
            old=before.get(r["block"])
            if old is None:
                continue
            require(a["prompt_sha256"]==r["prompt_sha256"]==old["prompt_sha256"],"Different document")
            details.append(dict(length=n,mode=r["mode"],prior=old["mode"],input=r["block"],task=a["task"],
                matched=matches,all_equal=all(a[k]==r[k]==old[k] for k in
                ("token_ids","answer","correct_positions","exact_answer","expected")),
                original=a["ttft_s"],previous=old["ttft_s"],new=r["ttft_s"],
                original_peak=a["peak_gib"],previous_peak=old["peak_gib"],new_peak=r["peak_gib"],
                visible_exact=[x["exact_answer"] for x in (a,old,r)],
                elapsed=[x["engine_seconds"] for x in (a,old,r)],
                order=[x["mode"] for x in sorted([a,old,r],key=lambda y:y["created_unix"])]))
    return dict(completed=len(trials),errors=errors,unpaired=missing,summary=summary,three_way=details)

def markdown(result):
    text=["# AWS M4 fresh-document measurements", "",
          f'{result["completed"]} completed trials, {len(result["errors"])} errors, {len(result["unpaired"])} unpaired records.',
          "", "Qwen3-14B 4-bit with 4-bit K/V and 4× YaRN. No prompt reuse. Times start with prepared tokens in an initialized process. Peak is sampled process memory, including mapped weights.",
          "", "## Held-out inputs", "",
          "| Tokens | Mode | Pairs | First token, s | Wait saved | Peak, GiB | Decode, tok/s | Exact | Matched | Cache audit |",
          "|--:|:--|--:|--:|--:|--:|--:|--:|--:|:--|"]
    for r in result["summary"]:
        if r["phase"]!="holdout":
            continue
        gate="rejected" if r["rejected"] else "passed" if r["eligible"] else "unverified"
        text.append(f'| {r["length"]} | {r["mode"]} | {r["paired"]} | {r["ref_s"]:.2f} → {r["ttft_s"]:.2f} | '
                    f'{r["saving_pct"]:.2f}% | {r["baseline_peak"]:.2f} → {r["peak"]:.2f} | '
                    f'{r["native_ref"]:.2f} → {r["native"]:.2f} | {r["exact_ref"]} → {r["exact"]} | '
                    f'{r["matched"]}/{r["tested"]} | {gate} |')
    text+=["","Each average uses only paired requests. Exact counts score the visible answer. The 256 predictions per request include tokens after the stop marker. Identical outputs can reproduce mistakes.",
           "", "## Performance targets", "",
           "The 30% threshold uses the original engine on the same documents. Earlier optimized results are from separate overnight documents. Peak is the maximum sampled estimate across a set. A smaller set may miss occasional spikes.", "",
           "| Tokens | Mode | Wait range, s | 30% threshold, s | Pairs past 30% | Earlier optimized wait, s | Earlier peak, GiB | New peak, GiB |",
           "|--:|:--|--:|--:|--:|--:|--:|--:|"]
    for r in result["summary"]:
        if r["phase"]=="holdout":
            text.append(f'| {r["length"]} | {r["mode"]} | {r["fastest_s"]:.2f}–{r["slowest_s"]:.2f} | '
                        f'{r["limit_s"]:.2f} | {r["wins30"]}/{r["paired"]} | '
                        f'{r["prior_wait"]:.2f} ({r["prior_mode"]}, n={r["prior_count"]}) | '
                        f'{r["prior_peak"]:.2f} | {r["peak"]:.2f} |')
    if result["three_way"]:
        text+=["","## Same-document comparison", "",
            "Each triple lists original engine / previous optimized engine rerun / new candidate. Exact means all three gave the requested answer. A shared error means the outputs matched but the answer failed the task.",
            "The primary candidate is dayf-attnlean-1536. The dayj follow-up uses the same four 8K prompts and existing controls. Its predictions are excluded from the primary sample size.",
            "", "| Tokens | New candidate | Task | First token, s | Peak, GiB | Time through 256 tokens, s | Compared predictions | Visible answer |",
            "|--:|:--|:--|--:|--:|--:|--:|:--|"]
        for t in result["three_way"]:
            values=lambda xs:" / ".join(f"{v:.2f}" for v in xs)
            label="different" if not t["all_equal"] else "exact" if all(t["visible_exact"]) else "shared error"
            text.append(f'| {t["length"]} | {t["mode"]} | {t["task"]} | {values([t["original"],t["previous"],t["new"]])} | '
                        f'{values([t["original_peak"],t["previous_peak"],t["new_peak"]])} | '
                        f'{values(t["elapsed"])} | {t["matched"]}/256 | {label} |')
    text+=["", "## Screening inputs", "", "These rows use frozen overnight controls. Diagnostic cache checks compare active bytes and predictions and are excluded from the timings.", "",
           "| Tokens | Mode | Mean wait, s | Saved | Peak, GiB | State |","|--:|:--|--:|--:|--:|:--|"]
    for r in result["summary"]:
        if r["phase"]!="tune":
            continue
        state="rejected" if r["rejected"] else "audited" if r["audit"] else "screen only"
        text.append(f'| {r["length"]} | {r["mode"]} | {r["ttft_s"]:.2f} | {r["saving_pct"]:.2f}% | {r["peak"]:.2f} | {state} |')
    text+=["","## Audit coverage",""]
    for r in result["summary"]:
        if r["phase"]=="audit":
            text.append(f'- {r["length"]} {r["mode"]}. {r["matched"]}/{r["tested"]} predictions. Active cache and answer check {"passed" if r["audit"] else "failed"}.')
    if result["errors"] or result["unpaired"]:
        text+=["","## Excluded records",""]+["- "+i for i in result["errors"]+result["unpaired"]]
    return "\n".join(text)+"\n"

if __name__=="__main__":
    root=Path(sys.argv[1])
    past=root.parent/"night1"
    rows=[json.loads(p.read_text()) for p in sorted(root.glob("*-*.json")) if p.name.startswith(("audit-","tune-","holdout-"))]
    if (root/"controls.json").exists():
        data=json.loads((root/"controls.json").read_text())
        if not rows:
            rows=json.loads((root/"trials.json").read_text())
        result=compare(rows,data["trials"],data["plan"])
    else:
        result=compare(rows,json.loads((past/"trials.json").read_text()),json.loads((past/"plan.json").read_text()))
    text=markdown(result)
    for key,data in [("report.md",text),("summary.json",json.dumps(result,indent=2,allow_nan=False)),
                     ("trials.json",json.dumps(rows,indent=2,allow_nan=False))]:
        temp=root/(key+".tmp")
        temp.write_text(data)
        temp.replace(root/key)
    print(text)
