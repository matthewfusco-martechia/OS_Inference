"""Assess compact overnight artifacts without running any model or accessing AWS."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def compare(root):
    status, plan, rows = [json.loads((root / name).read_text()) for name in
                          ("status.json", "plan.json", "trials.json")]
    runner = Path(__file__).with_name("campaign.py")
    check(hashlib.sha256(runner.read_bytes()).hexdigest() == plan["source_sha"], "Different runner revision")
    check(len({r["id"] for r in rows}) == len(rows), "Duplicate trial")
    if status["state"] == "complete":
        check(len(rows) == status["completed"] + status["failed"], "Incomplete download")
        check(status["worker_seconds"] > 8*3600 and status["wall_seconds"] >= 33300, "Short run")
    blocks = defaultdict(dict)
    excluded = defaultdict(set)
    for r in rows:
        n, mode = r["n"], r["mode"]
        if not r["ok"]:
            if mode != "original":
                excluded[n].add(mode)
            continue
        audit = r["phase"] in ("audit", "confirm")
        check(plan["sha_by_mode"][mode][int(audit)] == r["binary_sha256"], "Mixed builds")
        check(n in (8192, 32704) and r["swapouts_pages"] == r["reused_tokens"] == 0, "Invalid trial")
        check(r["prediction_count"] == len(r["token_ids"]) == (256 if r["phase"] == "holdout" else 64),
              "Incomplete predictions")
        tokens = json.dumps(r["token_ids"], separators=(",", ":")).encode()
        check(hashlib.sha256(tokens).hexdigest() == r["tokens_sha256"], "Changed predictions")
        check(0 < r["ttft_s"] <= r["first_text_s"] and r["decode_tps"] > 0, "Invalid timing")
        if audit:
            check(r["active_bytes"] == n*40*8*2*72 and len(r["cache_sha256"]) == 64, "Missing cache bytes")
        check(mode not in blocks[r["block"]], "Repeated arm")
        blocks[r["block"]][mode] = r
    passed, tested = set(), 0
    for block in blocks.values():
        if "original" not in block:
            continue
        a = block["original"]
        for m, b in block.items():
            if m == "original":
                continue
            keys = ("n","seed","task","expected","prompt_sha256","record_positions",
                    "mlx_revision","cache_allocated_bytes","prediction_count","phase")
            check(all(a[k] == b[k] for k in keys), "Incompatible pair " + b["id"])
            good = all(a[k] == b[k] for k in ("token_ids","answer","correct_positions","exact_answer"))
            if a["phase"] in ("audit","confirm"):
                good = good and a["cache_sha256"] == b["cache_sha256"]
                tested += 1
                if good:
                    passed.add((a["n"], m))
            if not good:
                excluded[a["n"]].add(m)
    text = ["# Overnight OS Inference results", "",
            f"{status['state'].title()} · {status['started']} to {status['updated']}", "",
            f"{status['completed']} completed trials and {status['failed']} failed trials. "
            f"Successful workers ran for {status['worker_seconds']/3600:.2f} hours. "
            f"{len(passed)} of {tested} paired checks matched both active cache data and predictions.", ""]
    for n in (8192, 32704):
        text += [f"## {n:,} input tokens", "",
                 "Excluded modes include " + (", ".join(sorted(excluded[n])) or "none so far") + ".", ""]
        held = [b for b in blocks.values() if "original" in b and b["original"]["phase"] == "holdout"
                and b["original"]["n"] == n]
        modes = sorted({m for b in held for m in b if m != "original" and m not in excluded[n]})
        if not modes:
            text += ["No eligible held-out pairs yet.", ""]
            continue
        text += ["| Mode | Pairs | First token s | Less waiting | Median tok/s | Total s | Peak GiB | Late GiB | Matches | Exact answers |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        common = [b for b in held if all(m in b for m in modes)]
        if not common:
            text += ["", "Waiting for a complete comparison across eligible modes.", ""]
            continue
        arms = {}
        for m in ["original", *modes]:
            if m != "original":
                check((n,m) in passed, "Missing audit for " + m)
            rs = [b[m] for b in common]
            ttft = statistics.mean(r["ttft_s"] for r in rs)
            total = statistics.mean(r["engine_seconds"] for r in rs)
            peak = max(r["peak_gib"] for r in rs)
            tps = statistics.median(r["decode_tps"] for r in rs)
            late = [r["late_gib"] for r in rs if r["late_gib"] is not None]
            late_label = f"{statistics.median(late):.2f}" if late else "—"
            arms[m] = dict(ttft=ttft, total=total, peak=peak, tps=tps)
            saving = 100 * (1 - ttft/arms["original"]["ttft"])
            count = sum(r["exact_answer"] for r in rs)
            match = sum(x == y for b in common for x,y in zip(b["original"]["token_ids"], b[m]["token_ids"]))
            matches = "Reference" if m == "original" else f"{match}/{256*len(rs)}"
            text.append(f"| {m} | {len(rs)} | {ttft:.2f} | {saving:.1f}% | {tps:.2f} | "
                        f"{total:.2f} | {peak:.2f} | {late_label} | {matches} | {count}/{len(rs)} |")
        text.append("")
        for label, key, fn in [("Shortest wait","ttft",min), ("Fastest generation","tps",max),
                               ("Shortest total time","total",min), ("Lowest sampled peak","peak",min)]:
            winner = fn(arms, key=lambda m: arms[m][key])
            text.append(f"- {label} was observed with {winner}.")
        target = .7 * arms["original"]["ttft"]
        best = min(data["ttft"] for data in arms.values())
        text.append(f"- The 30% goal is {target:.2f} s. The fastest mean was "
                    f"{abs(best-target):.2f} s {'above' if best > target else 'below'} that time.")
        if "grouped" in arms:
            base = arms["grouped"]
            for name, candidate in arms.items():
                if name in ("original", "grouped"):
                    continue
                text.append(f"- Relative to grouped, {name} changed first-token time by "
                            f"{candidate['ttft']-base['ttft']:+.2f} s, generation by "
                            f"{candidate['tps']-base['tps']:+.2f} tok/s and peak by "
                            f"{candidate['peak']-base['peak']:+.2f} GiB.")
        if "combined" in modes:
            pick = plan["choices"][str(n)]
            text.append(f"- Combined used {pick['prefill']} prefill and {pick['decoder']} generation.")
        text += ["", f"Compared {len(common)} common requests. "
                 f"{len(held)-len(common)} other blocks with an original timing were incomplete for this set.", ""]
    text += ["## Limits", "",
             "Only new prompts after mode selection enter the table. Every pair uses the same prepared input IDs, "
             "Qwen3-14B 4-bit weights and 4-bit cache. Each request starts with an initialized engine, "
             "excluding model startup, tokenization and network time. The 256 forced predictions include "
             "tokens after the stop marker. Exact answers measure only the visible result. "
             "Peak is the highest sampled process estimate. Late is the median of estimates near the end of generation. "
             "Small differences may reflect noise. The inputs are synthetic, so these checks cannot establish "
             "general intelligence or packaged app performance.", ""]
    return status, "\n".join(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--save", type=Path, help="Write a new report only when the experiment completes")
    args = parser.parse_args()
    status, report = compare(args.directory)
    if args.save:
        check(status["state"] == "complete", "Run not complete")
        with args.save.open("x") as stream:
            stream.write(report)
    print(report)
