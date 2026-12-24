"""Collect or replay build fingerprints, operation checks and short layer traces.

Use --collect only in the isolated pbench directory. Offline replay uses the
archived evidence and the ten unchanged first-read source files beside this file.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median

here = Path(__file__).resolve().parent
ff = runpy.run_path(str(here / "ff_evidence.py"))
read, check, sha = ff["read"], ff["check"], ff["file_hash"]
variants = {
    "daysyncs": [("short", {})],
    "daysyncsb": [("short", {"joins_only":True})],
    "daysyncq": [("state", {})],
    "daysyncf": [("state", {"front":True})],
    "daysyncl": [("long", {})],
    "daysynclb": [("long", {"late_gpu":True})],
    "daysynclq": [("long", {}), ("state", {})],
    "daysynclf": [("long", {}), ("state", {"front":True})],
}
profiles = {"start":"daymmttb", "query":"daysyncq", "front":"daysyncf", "l":"daysyncl",
            "lb":"daysynclb", "lq":"daysynclq", "lf":"daysynclf", "end":"daymmttb"}


def collect(archive):
    builds = {}
    for name in variants:
        src = Path("source" + name)
        lines = (src/"hidden.log").read_text().splitlines()
        direct, scalar = [], []
        for line in lines:
            if line.startswith(("SYNCSHORT ", "MMTT ")):
                direct.append(json.loads(line.split(" ", 1)[1]))
            else:
                check(re.fullmatch(r"[A-Za-z0-9 ,\[\]-]+ unequal 0(?: 0)?", line), "numerical mismatch")
                scalar.append(line)
        builds[name] = dict(files={k:sha(src/k) for k in ff["sources"]},
                            programs=[sha(Path(name+s)/"oscilla") for s in ("","diag")],
                            direct=direct, unchanged=len(scalar), log_sha256=sha(src/"hidden.log"))
    return dict(builds=builds, layers={t:read(archive/f"profile-{t}.json") for t in profiles})


def verify(folder, data, base_dir):
    plans = {p["n"]:p for p in read(folder/"plans.json")}
    base = {k:(base_dir/k).read_text() for k in ff["sources"]}
    for script in ("speed", "memory", "views", "trim"):
        runpy.run_path(str(here/f"ff_{script}.py"))["stage"](base)
    check(data["builds"].keys() == variants.keys(), "build list")
    check(data["layers"].keys() == profiles.keys(), "profile list")
    for name, steps in variants.items():
        short = name.startswith("daysyncs")
        plan = plans[8192 if short else 32704]
        source = base.copy()
        if not short:
            runpy.run_path(str(here/"mm_tt.py"))["stage"](source, pair=True)
        for script, args in steps:
            runpy.run_path(str(here/f"sync_{script}.py"))["stage"](source, **args)
        b = data["builds"][name]
        check(b["files"] == {k:sha256(v.encode()).hexdigest() for k,v in source.items()},
              "staged source mismatch for " + name)
        mode = name + ("-attnrectc-1472" if short else "-attnclip-768")
        check(b["programs"] == plan["sha_by_mode"][mode], "different executable")
        prior = plan["methods"][1]
        for field in ("env","metal"):
            check(plan[field][mode] == plan[field][prior], "changed " + field)
        check(b["unchanged"] == 68 and ff["audit"]["is_sha"](b["log_sha256"]), "kernel checks")
        expected = {"q","o","gate_up","down"} if short else {"front_down","tail_pair"}
        rows = b["direct"]
        check(len(rows) == len(expected) and {r["workload"] for r in rows} == expected, "direct workloads")
        for r in rows:
            check(r["fp32_diff"] == r["bf16_diff"] == 0, "direct output mismatch")
            if short:
                check(r["queue_first"] is (name == "daysyncs"), "queue variant")
                if r["workload"] == "gate_up":
                    times = [r[k] for k in ("first_ready_ns","gate_ns","up_wait_ns","up_ns","gpu_tail_ns")]
                    check(r["rows"] == 8191 and r["cpu_columns"] == 5376 and
                          min(times) >= 0 and sum(times) == r["elapsed_ns"], "direct synchronization")
                else:
                    check(r["output_shape"] == [1,8191,5120], "join shape")
            else:
                check(r["cast_included"] and r["cast_diff"] == 0, "widened activation")
    prior = plans[32704]
    for tag, name in profiles.items():
        trace = data["layers"][tag]
        mode = name+"-attnclip-768"
        check(trace["mode"] == mode and trace["n"] == 32704 and trace["swapouts_pages"] == 0,
              "profile run")
        check(trace["binary_sha256"] == prior["sha_by_mode"][mode][0]
              and trace["env"] == prior["env"][mode] and trace["metal_sha256"] == prior["metal"][mode]
              and trace["prompt_sha256"] == ff["audit"]["PROMPTS"][32704,"tune"], "profile control")
        rows = trace["rows_ms"]
        check(len(rows) == 6 and all(row.keys() == rows[0].keys() and min(row.values()) >= 0
              and math.isclose(sum(row.values()), 2*row["total"]) for row in rows), "stage times")
        check(trace["median_ms"] == {k:round(median(row[k] for row in rows[1:]),2) for k in rows[0]},
              "profile medians")
    for p in plans.values():
        scores = read(folder/"verified.json")["lengths"][str(p["n"])]["screens"]
        options = p["screens"] + p["methods"][2:]
        best = min((scores[k]["ttft_s"], scores[k]["peak_gib"], k) for k in options
                   if scores[k]["status"] == "match" and scores[k]["peak_gib"] < 12)
        check(best[2] == p["methods"][2], "selection rule")
    print("Replayed eight builds and eight layer profiles. Both selections matched the screening rule.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    out = args.directory/"diagnostics.json"
    evidence = collect(args.directory) if args.collect else read(out)
    verify(args.directory, evidence, Path("sourcedayp") if args.collect else here)
    if args.collect:
        out.write_text(json.dumps(evidence, allow_nan=False, indent=2)+"\n")
