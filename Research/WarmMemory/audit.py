"""Read only published, identified synthetic exports. No access to a runner or checkpoint."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import json

HERE = Path(__file__).resolve().parent
DEV = HERE.parents[1]
E = DEV / "Review/docs/prefill/project-cycle2/evidence"
PINS = {
    "footprint-02": "b5b2e557052a2187695015bab76f7f86f2baa188c6a380644e573f89f090e7cb",
    "w-generation-32704-01": "2d9c43abacdcda8411fd42a81cfdba7383fe037d3c0dde9138af617d22fab89c",
    "w-prompt-32704-01": "c9a62e9faa169d4529716760d6724dba356065dbc58c422153c3f9fd5e6cde27",
    "v-screen-32704-01": "e994c5ac7135f739c59463bb302321bfff2159a9cd17d9a9d05c6c3c0a2d1dad",
}
M = 1 << 20


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, pin):
    check(path.resolve(strict=True) == path and path.is_file(), "unavailable export")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "unapproved export")
    return json.loads(raw)


def panel(name):
    base = E / name
    idx = read(base/"index.json", PINS[name])
    doc = read(base/"verified.json", idx["report_sha256"])
    check(not idx["study"]["stopped"] and doc["pin"] == idx["study"]["pin"], "wrong panel")
    if name == "footprint-02":
        check(doc["complete"] and doc["verified"] == 8 and not doc["release_qualified"], "incomplete")
        return doc, []
    n = 16 if name.startswith("v-") else 200
    summary = doc["summary"]
    check(summary["complete"] and len(doc["runs"]) == n and summary["all_correct"] == n*3//2
          and not summary["release_qualified"] and summary.get("target_met", summary.get("advance")) is False,
          "preserve original failure")
    files = idx["files"]
    out = []
    for i, report in enumerate(doc["runs"]):
        filename = f"{i:02}.json"
        item = read(base/"data"/filename, files[filename])
        m = item["marker"]
        b, a = m["before"], m["after"]
        check(item["index"] == i and item["pin"] == doc["pin"] and m["n"] == 32704
              and report["command"][1] == m["run"] and report["mode"] == m["mode"]
              and report["initial_rss_bytes"] == b["peak_resident_bytes"]
              and report["lifetime_rss_bytes"] == a["peak_resident_bytes"]
              and report["lifetime_footprint_bytes"] == a["peak_footprint_bytes"]
              and m["preload"]["retained_bytes"] == 0 and b["cache_mlx_bytes"] == 0,
              "warm identity")
        samples = item["trace"]["samples"]
        # Endpoints of sweeps, not synchronous request measurements.
        early = [x["rows"]["TOTAL"]["dirty_bytes"] for x in samples if x["seconds"] < 2.5]
        out.append(dict(mode=m["mode"], before=b, after=a, early=median(early) if early else None))
    check(sum(r["task_exact"].get("agent_a") is False for r in doc["runs"]) == n//2, "agent outcome")
    check({(r["before"]["active_mlx_bytes"],r["before"]["peak_mlx_bytes"]) for r in out}
          == {(8307927048,8705002520)}, "MLX counter discrepancy")
    return doc, out


def summarize(rows, fields, split):
    """Describe two clearly separated bands using all observations. No adjustment to any gate."""
    lo = [r for r in rows if r[0] < split]
    hi = [r for r in rows if r[0] >= split]
    check(hi and lo and all(len(r) == len(fields) for r in rows), "ambiguous bands")
    check(min(r[0] for r in hi)-max(r[0] for r in lo) > 4*M, "no clear separation")
    get = lambda group: [median(c) for c in zip(*group)]
    a,b = get(lo),get(hi)
    return dict(low=len(lo), high=len(hi), low_high_medians_bytes=dict(zip(fields,zip(a,b))),
                high_minus_low_median_bytes={k:y-x for k,x,y in zip(fields,a,b)})


def footprint(report):
    grouped = {"8192": [], "32704": []}
    for x in report["rows"]:
        n = x["job"].split("-")[2]
        phases = x["memory"]["phase_counters"]
        u = phases["tokenizer"]
        grouped[n].append([u["footprint"], u["internal"], u["rss"], u["compressed"],
                     u["footprint_peak"], u["rss_peak"], phases["setup"]["footprint"],
                     phases["ready"]["footprint"], phases["ready"]["rss"]])
    return {n:summarize(rows, ["tokenizer_footprint","tokenizer_internal","tokenizer_rss","tokenizer_compressed",
                            "peak_footprint_so_far","peak_rss_so_far","setup_footprint",
                            "ready_footprint","ready_rss"], 65*M) for n, rows in grouped.items()}


def warm(records):
    keys = ("peak_resident_bytes","peak_footprint_bytes","resident_bytes","footprint_bytes",
            "active_mlx_bytes","cache_mlx_bytes","peak_mlx_bytes")
    columns = [f"{k}_{v}" for k in ("before","after") for v in keys]+["early_dirty"]
    summary = {}
    for mode in sorted({r["mode"] for r in records}):
        subset = [r for r in records if r["mode"] == mode]
        check(all(r["early"] is not None for r in subset), "missing early sweep")
        rows = [[r[k][v] for k in ("before","after") for v in keys]+[r["early"]] for r in subset]
        summary[mode] = summarize(rows, columns, 146*M)
    return summary


def audit():
    out = {"footprint-02": footprint(panel("footprint-02")[0])}
    for name in list(PINS)[1:]:
        doc, records = panel(name)
        out[name] = dict(by_mode=warm(records), original_target=False, quality_credit=False,
                         reset_mlx=dict(active=8307927048, cached=0, peak=8705002520),
                         wrong_a=len(records)//2,
                         original_memory_vetoes=doc["summary"].get("memory_regressions"))
    return out


if __name__ == "__main__":
    print(json.dumps(audit(),sort_keys=True,separators=(",",":")))
