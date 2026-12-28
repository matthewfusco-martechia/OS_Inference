"""Re-measure the original M5 engine to anchor the first-token target.

The separate, pre-existing baseline executable runs after the paired screen.
This check is descriptive. Only the counterbalanced pairs select schedules.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
from statistics import mean
import subprocess
import sys

HERE = Path(__file__).resolve().parent
verify = runpy.run_path(str(HERE/"schedule_verify.py"))
runner = runpy.run_path(str(HERE/"schedule_run.py"))
check, parse = verify["check"], verify["parse"]
encode = runner["encode"]
JOBS = ("dictionary-original-8192", "logbook-original-8192",
        "logbook-original-32704", "dictionary-original-32704")


def run(root, index):
    check(os.environ.get("OS_LOCAL_M5_QUEUE")=="1" and os.environ.get("OS_CORE_QUEUE")=="1",
          "Use serial inference queue")
    check(0 <= index < len(JOBS), "Invalid baseline job")
    table = runner["stage"]["controls"]()
    name = JOBS[index]
    n = name.split("-")[-1]
    spec = table[n]["original"]
    records = root/"records"
    records.mkdir(parents=True,exist_ok=True)
    check(all((records/(key+".json")).is_file() for key in JOBS[:index]), "Missing previous baseline")
    work = root/"private"/name
    work.mkdir(parents=True)
    clocks = runner["clock"]("start")
    subprocess.run([sys.executable,"-I","-B",str(HERE/"low_run.py"),"m5",str(work),name,json.dumps(spec)],
                   check=True)
    clocks.update(runner["clock"]("end"))
    report = (work/(name+"-report.json")).read_bytes()
    row = parse(report)
    verify["clocks"](clocks,row,name,(0,0))
    trace = runner["collect"](work/(name+".json"),row)
    (records/(name+".clock.json")).write_bytes(encode(clocks))
    (records/(name+".samples.json")).write_text(json.dumps(trace,separators=(",",":"))+"\n")
    with (records/(name+".json")).open("xb") as f:
        f.write(report)


def summary(original, folders):
    registry, controls = verify["archive"]()
    results = {}
    old = verify["ARCHIVE"]
    sums = verify["pinned"](old/"SHA256SUMS", verify["ARCHIVE_PIN"]).decode().splitlines()
    pins = {name:pin for pin,name in (line.split("  ",1) for line in sums)}
    previous = (0,0)
    for size in ("8192","32704"):
        root, pin = folders[size]
        replay = verify["verify"](root,pin)
        screen = replay["lengths"][size]
        last = parse((root/("logbook-current-"+size+".clock.json")).read_bytes())
        previous = max(previous,(last["end_unix"],last["end_uptime_s"]))
        rows = []
        for name in JOBS:
            task, arm, n = name.split("-")
            if size != n:
                continue
            row = parse((original/(name+".json")).read_bytes())
            expected = parse(verify["pinned"](old/"m5"/(name+".json"), pins["m5/"+name+".json"]))
            constants = {k:v for k,v in expected.items() if k not in (*verify["TIMING"], "before")}
            check(set(row) == set(expected),"Unexpected baseline fields")
            verify["fields"](row,name,**constants)
            check(row["binary_sha256"] == registry[n]["original"]["binary"] and row["completed"] and
                  row["reused_tokens"] == row["swapouts_pages"] == 0 and
                  row["token_ids"] == controls[n,task]["token_ids"], "Baseline drift")
            clocks = parse((original/(name+".clock.json")).read_bytes())
            previous, power, gap = verify["clocks"](clocks,row,name,previous)
            check(power == screen["power"], "Different baseline power source")
            samples = parse((original/(name+".samples.json")).read_bytes())
            verify["trace"](samples,row,name)
            rows.append(row)
        seconds = mean(row["ttft_s"] for row in rows)
        routes = {"current":screen["current"]["mean_s"]}
        routes.update({k:v["candidate_s"] for k,v in screen["variants"].items()})
        results[size] = dict(power=screen["power"], original_s=seconds,
            original_peak_gib=max(r["peak_gib"] for r in rows),target_s=.4*seconds,
            routes={key:dict(mean_s=t,saved_pct=100*(seconds-t)/seconds,
                             latency_target_met=t<=.4*seconds) for key,t in routes.items()})
    return dict(lengths=results, scope="Original engine measured after the paired schedule screen on the same "
                "power source. Two documents per arm. Use paired results to evaluate the schedule change.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--index",type=int)
    parser.add_argument("--short",nargs=2,metavar=("RECORDS","PIN"))
    parser.add_argument("--long",nargs=2,metavar=("RECORDS","PIN"))
    args = parser.parse_args()
    if args.index is not None:
        run(args.folder.resolve(),args.index)
    else:
        if not (args.short and args.long):
            parser.error("Supply --index or both --short and --long")
        print(json.dumps(summary(args.folder,{"8192":(Path(args.short[0]),args.short[1]),
                                             "32704":(Path(args.long[0]),args.long[1])}),
                         indent=2,allow_nan=False))
