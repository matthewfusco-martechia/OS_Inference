"""Review completed M4 samples and replay KV allocation policies without loading a model."""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import time

MIB = 2**20
GIB = 2**30
LIMIT = 131072
PAGE = 512
BYTES = 40 * 8 * 2 * (64 + 4 + 4)
MARGIN = 1024


def require(test, message):
    if not test:
        raise ValueError(message)


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(data if isinstance(data, str) else json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def capacity(prior, total, keep, policy):
    """The baseline mirrors reserve(_:keep:). Alternatives are proposals only."""
    require(0 < total <= LIMIT and 0 <= keep <= min(prior, total), "Invalid capacity request")
    margin = 0 if policy == "tight" else MARGIN
    target = min(LIMIT, (total + margin + PAGE - 1) // PAGE * PAGE)
    reclaim = (policy == "reclaim" and keep == 0 and prior >= 2*target
               and prior-target >= 4096)
    if prior < total or reclaim:
        return target
    return prior


def exercise():
    # Include every possible request length, including page ends and context limit.
    t0 = time.process_time()
    for n in range(1, LIMIT+1):
        expected = math.ceil(min(n+MARGIN, LIMIT)/PAGE)*PAGE
        require(capacity(0, n, 0, "current") == expected, "Baseline alignment")
        keep = min(n, 1)
        for policy in ("current", "tight", "reclaim"):
            a = capacity(0, n, 0, policy)
            b = capacity(LIMIT, n, 0, policy)
            c = capacity(LIMIT, n, keep, policy)
            require(n <= a <= b <= LIMIT and a % PAGE == b % PAGE == 0, "Insufficient capacity")
            require(c == LIMIT, "Live prefix was discarded")
        if time.process_time()-t0 > .004:
            time.sleep(.26)
            t0 = time.process_time()
    sequences = {
        "long document then short fresh chat": [(32704+64,0), (512+256,0)],
        "long document then related question": [(32704+64,0), (32704+64,18396)],
        "alternating independent documents": [(n+64,0) for n in (32704,8192)*6],
        "growing conversation": [(n+256,max(0,n-512)) for n in range(512,32769,512)],
        "restart and continue": [(32704+64,0)]+[(n+256,max(0,n-512)) for n in range(512,8193,512)],
    }
    totals = {}
    for name, reqs in sequences.items():
        totals[name] = {}
        for policy in ("current", "tight", "reclaim"):
            cap = changes = copies = 0
            samples = []
            for total, keep in reqs:
                new = capacity(cap,total,keep,policy)
                if new != cap:
                    changes += 1
                    copies += keep*BYTES
                cap = new
                samples.append(cap*BYTES/MIB)
            totals[name][policy] = dict(changes=changes, final_mib=samples[-1],
                                        mean_mib=statistics.mean(samples), copied_mib=copies/MIB)
    require(totals["long document then short fresh chat"]["reclaim"]["final_mib"] == 90, "Reset")
    require(totals["long document then related question"]["reclaim"]["changes"] == 1, "Prefix")
    return dict(lengths=LIMIT, policies=3, bytes_per_token=BYTES, traces=totals)


def audit_trace(root, row):
    require(re.fullmatch(r"[a-z0-9-]+", row["id"]), "Bad trial key")
    file = root / "raw" / (row["id"]+".json")
    require(file.stat().st_size < 8*MIB, "Unexpected trace size")
    d = json.loads(file.read_text())
    require(d["completed"] and d["swapouts_pages"] == 0 and d["reused_tokens"] == 0, "Non-fresh trial")
    fields = ("prompt_sha256","tokens_sha256","expected","answer","token_ids","cache_allocated_bytes")
    require(all(d[k] == row[k] for k in fields), "Compact record differs")
    require(d["input_tokens"] == row["n"] and d["total"] == row["n"]+row["prediction_count"], "Length")
    actual = capacity(0, d["total"], 0, "current")*BYTES
    require(actual == d["cache_allocated_bytes"], "KV allocation mismatch")
    points = []
    for sample in d["samples"]:
        proc = sample.get("process")
        if not proc:
            continue
        raw = proc["rows"]
        def resident(r):
            return r["dirty_bytes"] - r["swapped_or_compressed_bytes"] + r["clean_bytes"] + r["reclaimable_bytes"]
        mapped = raw.get("mapped file")
        base = resident(raw["TOTAL"])
        extra = max(0, mapped["wired_bytes"]-resident(mapped)) if mapped else 0
        count = max(base+extra, raw["TOTAL"]["wired_bytes"])
        require(count == proc["estimate"]["estimated_resident_bytes"], "Footprint mismatch")
        points.append((proc["seconds"], count/GIB))
    require(points, "No valid process samples")
    top_t, peak = max(points,key=lambda p:p[1])
    require(abs(peak-row["peak_gib"]) < 1e-8, "Peak mismatch")
    duration = points[-1][0] - points[0][0]
    require(duration > 0, "Incomplete trace")
    # Use sample times, which include process setup. Do not label these as TTFT slices.
    exposure = sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(points,points[1:]))
    require(all(b[0]>a[0] for a,b in zip(points,points[1:])), "Clock order")
    answer = row["answer"]
    expected = row["expected"]
    values = re.findall(r"(?<!\d)\d{6}(?!\d)",answer) if len(expected)>1 else [answer]
    matches = [i < len(values) and values[i] == value for i,value in enumerate(expected)]
    require(sum(matches)==row["correct_positions"] and (answer.split()==expected)==row["exact_answer"],
            "Score mismatch")
    return dict(samples=len(points), peak_gib=peak, peak_at_s=top_t, mean_gib=exposure/duration,
                exposure_gib_s=exposure, observed_seconds=duration, kv_mib=actual/MIB,
                reserved_unused_mib=(actual-d["total"]*BYTES)/MIB,
                correct=matches, task=row["task"], mode=row["mode"], n=row["n"], phase=row["phase"])


def summarize(rows, traces, failures, models, status):
    blocks = defaultdict(dict)
    excluded = set()
    for r in rows:
        if r["ok"] and r["id"] in traces:
            blocks[r["block"]][r["mode"]]=r
        else:
            excluded.add((r["n"],r["mode"]))
    passed = set()
    mismatches = {}
    for block in blocks.values():
        a = block.get("original")
        if not a:
            continue
        for mode,b in block.items():
            if mode == "original":
                continue
            same = all(a[k] == b[k] for k in ("prompt_sha256","tokens_sha256","token_ids","answer","expected"))
            if a["phase"] in ("audit","confirm"):
                same = same and (a["cache_sha256"] == b["cache_sha256"])
                if same:
                    passed.add((a["n"],mode))
            if not same:
                excluded.add((a["n"],mode))
                first = next((i for i,(x,y) in enumerate(zip(a["token_ids"],b["token_ids"])) if x!=y),None)
                mismatches[b["id"]] = dict(first_token_difference_zero_based=first,
                                            cache_same=a.get("cache_sha256")==b.get("cache_sha256"))
    lines = ["# OS Inference memory and quality review", "",
             f"{status['state'].title()} · {status['updated']} · {len(traces)} completed traces · "
             f"{sum(t['samples'] for t in traces.values()):,} process samples", "",
             f"Found {len(failures)} trace errors and {len(mismatches)} differences from paired controls. "
             "Audit runs include cache hashing and are kept out of the latency comparisons.", ""]
    results = {}
    for n in (8192,32704):
        lines += [f"## {n:,} input tokens",""]
        audits = [p for p in traces.values() if p["phase"]=="audit" and p["n"]==n]
        if audits:
            lines += ["Observed audit peaks in GiB, with diagnostic instrumentation. " +
                      ", ".join(f"{p['mode']} {p['peak_gib']:.2f}" for p in audits)+".",""]
        holdout = [b for b in blocks.values() if "original" in b and b["original"]["n"]==n
                   and b["original"]["phase"]=="holdout"]
        eligible = sorted({m for b in holdout for m in b if m!="original" and (n,m) in passed
                           and (n,m) not in excluded})
        common = [b for b in holdout if all(m in b for m in eligible)]
        if not common or not eligible:
            lines += ["Waiting for matched held-out requests.",""]
            continue
        table = {}
        lines += [f"Common held-out requests per mode · {len(common)}","",
                  "| Mode | Peak GiB | Mean GiB | GiB·s per request | First token s | Decode tok/s | Full 256 tokens s |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for mode in ["original",*eligible]:
            rs = [b[mode] for b in common]
            ts = [traces[r["id"]] for r in rs]
            m = dict(peak=max(t["peak_gib"] for t in ts),
                     mean=statistics.mean(t["mean_gib"] for t in ts),
                     exposure=statistics.mean(t["exposure_gib_s"] for t in ts),
                     first=statistics.mean(r["ttft_s"] for r in rs),
                     tps=statistics.median(r["decode_tps"] for r in rs),
                     total=statistics.mean(r["engine_seconds"] for r in rs))
            table[mode] = m
            lines.append(f"| {mode} | {m['peak']:.2f} | {m['mean']:.2f} | {m['exposure']:.0f} | "
                         f"{m['first']:.2f} | {m['tps']:.2f} | {m['total']:.2f} |")
        lines += ["", "Fastest measured full request by sampled process memory budget", ""]
        limits = {}
        for budget in (10,11,12,13,14,16):
            fit = [m for m in table if table[m]["peak"]<=budget]
            fastest = min(fit,key=lambda m:table[m]["total"]) if fit else None
            limits[budget]=fastest
            lines.append(f"- {budget} GiB · {fastest or 'no tested path within budget'}")
        lines += ["", "Answer accuracy by document type for the shared original predictions", ""]
        quality = {}
        for task in sorted({b["original"]["task"] for b in common}):
            rs = [b["original"] for b in common if b["original"]["task"]==task]
            slots = [t for r in rs for t in traces[r["id"]]["correct"]]
            quality[task] = dict(exact=sum(x["exact_answer"] for x in rs), count=len(rs),
                                 positions=sum(slots), tested=len(slots))
            lines.append(f"- {task} · {quality[task]['exact']}/{len(rs)} exact answers, "
                         f"{sum(slots)}/{len(slots)} correct positions.")
        results[n] = dict(inputs=len(common), modes=table, by_budget=limits, quality=quality)
        lines.append("")
    lines += ["## Allocation simulation", "",
              f"Checked {models['lengths']:,} request lengths using three policies at {BYTES:,} bytes "
              "of K/V per token. The estimates below cover cache capacity only. They exclude weights, "
              "temporary arrays and operating system memory.", "",
              "| Workload | Policy | Final MiB | Mean MiB | Resizes | Prefix MiB copied |",
              "|---|---|---:|---:|---:|---:|"]
    for name,policies in models["traces"].items():
        for mode,d in policies.items():
            lines.append(f"| {name} | {mode} | {d['final_mib']:.1f} | {d['mean_mib']:.1f} | "
                         f"{d['changes']} | {d['copied_mib']:.1f} |")
    lines += ["","The current policy leaves 1,024 tokens of headroom and keeps capacity after a reset. "
              "The tight policy rounds the requested size to pages without headroom. The reclaim policy "
              "retains headroom and allows shrinking only on zero reuse when the old cache is at least "
              "twice as large and would release at least 4,096 token slots. Alternating lengths can "
              "increase allocation churn. Only the current policy is measured by the main experiment.","",
              "Peak memory is sampled and may miss short spikes. Mean memory and GiB·s use the interval "
              "between the first and last process samples, including setup. They do not measure bandwidth. "
              "Each budget applies only to the inference process. Actual hardware also needs room for other workloads.",""]
    return dict(results=results, differences=mismatches), "\n".join(lines)


def refresh(root, dest, models):
    rows = json.loads((root / "trials.json").read_text())
    status = json.loads((root / "status.json").read_text())
    data = dest / "trace-review.json"
    old = json.loads(data.read_text()) if data.is_file() else {}
    traces, errors = old.get("traces", {}), {}
    for row in rows:
        key = row["id"]
        if not row["ok"] or key in traces:
            continue
        try:
            traces[key] = audit_trace(root,row)
        except (OSError,KeyError,ValueError,TypeError) as exc:
            errors[key]=type(exc).__name__+" "+str(exc)[:120]
        time.sleep(.15)
    summary, body = summarize(rows,traces,errors,models,status)
    payload = dict(state=status["state"],updated=status["updated"], seen=len(rows), checked=len(traces),
                   samples=sum(s["samples"] for s in traces.values()), errors=errors, **summary,
                   simulation=models, traces=traces)
    write(data,payload)
    write(dest/"memory-review.md",body)
    print(status["state"],status["updated"],len(traces),payload["samples"],len(errors),flush=True)
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--until",type=int)
    parser.add_argument("--bucket")
    args=parser.parse_args()
    root=args.directory.resolve()
    dest=root/"parallel"
    dest.mkdir(exist_ok=True)
    policy=dest/"capacity.json"
    if not policy.exists():
        model=exercise()
        write(policy,model)
    models=json.loads(policy.read_text())
    last_upload=0
    while True:
        payload=refresh(root,dest,models)
        terminal=payload["state"]!="running"
        if args.bucket and (terminal or time.time()-last_upload>1100):
            require(re.fullmatch(r"[a-z0-9.-]+",args.bucket),"Invalid bucket")
            try:
                for name in ("trace-review.json","memory-review.md"):
                    subprocess.run(["aws","s3","cp","--only-show-errors",str(dest/name),
                                    f"s3://{args.bucket}/results/night1/parallel/{name}"],
                                   timeout=40,check=True,capture_output=True)
                last_upload=time.time()
            except (OSError,subprocess.SubprocessError):
                if terminal:
                    raise
        if terminal or not args.until or time.time()>=args.until or (dest/"STOP").exists():
            break
        time.sleep(125)
    if payload["errors"]:
        raise SystemExit("Review trace discrepancies")


if __name__=="__main__":
    main()
