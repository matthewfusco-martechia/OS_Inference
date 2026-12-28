"""Serial M5 schedule experiment. Run in private pbench under the device lock.

Register with --init, retain the printed digest, then use --pin DIGEST and
--index N in order. Power continuity, idle checks and private trace retention
matter. A failed attempt requires a new folder for the affected comparison.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE/"schedule_stage.py"))
memory = runpy.run_path(str(HERE/"memory_samples.py"))
check, encode = stage["check"], stage["encode"]


def register(output, n):
    plan = stage["plan"](Path.cwd(), {k:list(arms)[1:] for k,arms in stage["NAMES"].items()
                                     if n is None or n == k})
    output.mkdir(parents=True, mode=0o700)
    (output/"private").mkdir(mode=0o700)
    (output/"records").mkdir(mode=0o700)
    payload = encode(plan)
    (output/"records/plan.json").write_bytes(payload)
    print(sha256(payload).hexdigest())


def power():
    header = subprocess.check_output(["/usr/bin/pmset","-g","batt"], text=True).splitlines()[0]
    result = header.split("'")[1]
    check(result in ("AC Power", "Battery Power"), "Unknown power")
    return result


def clock(stage):
    source = power()
    return {stage+"_power":source, stage+"_uptime_s":time.monotonic(), stage+"_unix":time.time()}


def collect(path, row):
    raw = json.loads(path.read_bytes())
    for field in ("ttft_s", "prompt_sha256", "tokens_sha256", "token_ids", "cache_allocated_bytes"):
        check(raw[field] == row[field], "Trace from another attempt")
    samples = []
    for item in raw["samples"]:
        p = item["process"]
        if not p:
            continue
        sample = [p["seconds"], item["system"]["seconds"]]
        for group in ("TOTAL", "mapped file"):
            counters = p["rows"].get(group)
            sample.extend([counters[c] for c in memory["counters"]] if counters else [0]*5)
        check(memory["estimated_bytes"](sample) == p["estimate"]["estimated_resident_bytes"], "Trace mismatch")
        samples.append(sample)
    check(len(samples) >= 2 and max(map(memory["estimated_bytes"],samples)) == row["peak_gib"]*2**30,
          "Peak mismatch or missing samples")
    return samples


def run(root, pin, index):
    check(os.environ.get("OS_LOCAL_M5_QUEUE") == "1" and os.environ.get("OS_CORE_QUEUE") == "1",
          "Run only in the serial M5 queue")
    folder = root/"records"
    raw = (folder/"plan.json").read_bytes()
    check(sha256(raw).hexdigest() == pin, "Changed job plan")
    plan = json.loads(raw)
    check(0 <= index < len(plan["schedule"]), "Invalid index")
    name = plan["schedule"][index]
    task, arm, n = name.split("-")
    prior = plan["schedule"][:index]
    check(all((folder/(key+".json")).is_file() and (folder/(key+".clock.json")).is_file()
              for key in prior), "Missing preceding result")
    check(not (folder/(name+".json")).exists(), "Existing result")
    spec = plan["builds"][n][("audit-" if task == "audit" else "")+arm]
    stage["controls"]()
    # The pinned runner has only one instrumented M5 slot named core.
    # Its normal reference slot rejects audits. The plan pins the actual
    # current diagnostic binary, distinct from each candidate diagnostic.
    alias = "reference" if arm == "current" and task != "audit" else "core"
    label = "-".join((task,alias,n))
    work = root/"private"/name
    work.mkdir(mode=0o700)
    start = clock("start")
    if prior and prior[-1].endswith("-"+n):
        previous = json.loads((folder/(prior[-1]+".clock.json")).read_bytes())
        check(previous["end_power"] == start["start_power"], "Power source changed within length")
    # In a separate process to isolate model state, environment and the MLX graph.
    subprocess.run([sys.executable,"-I","-B",str(HERE/"low_run.py"),"m5",str(work),label,
                    json.dumps(spec)], check=True)
    clocks = dict(start, **clock("end"))
    row = json.loads((work/(label+"-report.json")).read_bytes())
    check(row["arm"] == alias and row["binary_sha256"] == spec["binary"], "Unexpected build")
    if task == "audit" and arm == "current":
        row["arm"] = "reference"
    (work/"clock.json").write_bytes(encode(clocks))
    gap = clocks["end_unix"]-clocks["start_unix"]-(clocks["end_uptime_s"]-clocks["start_uptime_s"])
    check(abs(gap) <= .5 and clocks["start_power"] == clocks["end_power"], "Sleep or power interruption")
    if task != "audit":
        trace = collect(work/(label+".json"), row)
        table = folder/"memory.json"
        data = json.loads(table.read_bytes()) if table.exists() else dict(columns=memory["columns"],traces={})
        data["traces"][name] = trace
        temporary = folder/"memory.tmp"
        temporary.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
        temporary.replace(table)
    archive = stage["LOW"].parent
    baseline = json.loads((archive/(task+"-original-"+n+".json")).read_bytes())
    check(row["prompt_sha256"] == baseline["prompt_sha256"], "Prompt drift")
    same = row["token_ids"] == baseline["token_ids"]
    cache = task != "audit" or (row["active_bytes"],row["cache_sha256"]) == (
        baseline["active_bytes"],baseline["cache_sha256"])
    print(name, clocks["start_power"], "clock delta s", round(gap,4), "tokens", same, "cache", cache)
    check(arm != "current" or (same and cache), "Control differs from archived build")
    (folder/(name+".clock.json")).write_bytes(encode(clocks))
    (folder/(name+".json")).write_bytes(encode(row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--init",action="store_true")
    parser.add_argument("--length",type=int,choices=stage["NAMES"])
    parser.add_argument("--pin")
    parser.add_argument("--index",type=int)
    args = parser.parse_args()
    if args.init:
        register(args.output.resolve(),args.length)
    else:
        if args.index is None or not args.pin or args.length is not None:
            parser.error("Specify --init [--length N] or --pin PIN --index I")
        run(args.output.resolve(),args.pin,args.index)
