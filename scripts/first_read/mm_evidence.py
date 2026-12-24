"""Inspect the M4 matrix diagnostics. Replay checks need no GPU or model.

python3 -I -B -S mm_evidence.py docs/prefill/mm
Use --collect in the isolated pbench working directory only.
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
    "daymmready": ("ready", {}),
    "daymm": ("gpu", {}),
    "daymmtt": ("tt", dict(gate=True, pair=True)),
    "daymmttb": ("tt", dict(pair=True)),
    "daymmbank": ("bank", {}),
    "daymmpanel": ("direct", dict(layout="panel")),
    "daymmrows": ("direct", dict(layout="rows")),
    "daymmshuffle": ("direct", dict(layout="shuffle")),
}
aliases = {"daymmreadywarm":"daymmready", "daymmwarm":"daymm", "daymmbankwarm":"daymmbank"}
widths = {"daymmwide": ("daymm", 5376, 2752), "daymmwideb": ("daymm", 5440, 2752),
          "daymmttbwide": ("daymmttb", 5632, 1536)}
stages = {"start":"daytrim", "tt":"daymmtt", "ttb":"daymmttb", "banks":"daymmbank",
          "gpu":"daymm", "end":"daytrim"}


def numerical(path, cut):
    lines = [s for s in path.read_text().splitlines() if not s.startswith("MM")]
    check(all(re.fullmatch(r"[A-Za-z0-9 ,\[\]-]+ unequal 0(?: 0)?", s) for s in lines),
          "direct numerical mismatch")
    check(lines.count(f"FFN gate CPU weight [{cut}, 5120] unequal 0") == 3, "wrong CPU width")
    return dict(total=len(lines), ff=sum(s.startswith("FFN ") for s in lines),
                cut=cut, differences=0, log_sha256=sha(path))


def collect(archive):
    builds = {}
    for name in variants:
        src = Path("source" + name)
        rows = [json.loads(line.split(" ", 1)[1]) for line in (src/"hidden.log").read_text().splitlines()
                if line.startswith("MM")]
        builds[name] = dict(files={key:sha(src/key) for key in ff["sources"]},
                            programs=[sha(Path(name+ending)/"oscilla") for ending in ("", "diag")],
                            probes=rows, checks=numerical(src/"hidden.log", 5504))
    return dict(builds=builds, cpu=[json.loads(s) for s in (here/"cpu.jsonl").read_text().splitlines()],
                cpu_source=sha(here/"mm_cpu.cpp"),
                widths={name:numerical(here/f"width-{w}.log", w) for name, (_, w, _) in widths.items()},
                layers={tag:read(archive/f"profile-{tag}.json") for tag in stages})


def check_cpu(data):
    check(data["cpu_source"] == sha(here/"mm_cpu.cpp"), "CPU source changed")
    rows = data["cpu"]
    check(len(rows) == 48 and len({x["shape"] for x in rows}) == 12, "CPU coverage")
    for shape in {x["shape"] for x in rows}:
        samples = [x for x in rows if x["shape"] == shape]
        check([x["layout"] for x in samples] == ["NT","NN","TN","TT"], "layout coverage")
        for i in range(4):
            check(sorted(x["position"][i] for x in samples) == list(range(4)), "layout order")
        for x in samples:
            check(x["max_fp32_diff"] == x["max_bf16_diff"] == 0, "CPU output changed")
            check(len(x["samples_ns"]) == 4 and min(x["samples_ns"]) > 0 and
                  math.isclose(median(x["samples_ns"])/1e6, x["median_ms"], abs_tol=1e-6), "CPU timing")


def verify(folder, data, src):
    plans = read(folder/"plans.json")
    check_cpu(data)
    check(set(data["builds"]) == set(variants), "build list")
    check(data["widths"].keys() == widths.keys(), "width checks")
    for name, record in list(data["widths"].items()) + [(k,b["checks"]) for k,b in data["builds"].items()]:
        check(record["total"] == 68 and record["ff"] == 30 and record["differences"] == 0
              and record["cut"] == (widths[name][1] if name in widths else 5504)
              and ff["audit"]["is_sha"](record["log_sha256"]), "numerical checks for " + name)
    base = {k:(src/k).read_text() for k in ff["sources"]}
    for script in ("speed", "memory", "views", "trim"):
        runpy.run_path(str(here / f"ff_{script}.py"))["stage"](base)
    for name, (kind, options) in variants.items():
        staged = base.copy()
        runpy.run_path(str(here/f"mm_{kind}.py"))["stage"](staged, **options)
        observed = data["builds"][name]
        check(observed["files"] == {k:sha256(v.encode()).hexdigest() for k,v in staged.items()},
              "staged source for " + name)
        probes = observed["probes"]
        if kind == "ready":
            expected = {"down","gate_up"}
        elif kind == "tt":
            expected = {"front_down","tail_pair"}
            if options.get("gate"):
                expected.add("front_gate_up")
        else:
            expected = {"gate8","down8","pair32","down32"}
        check({r["workload"] for r in probes} == expected and len(probes)==len(expected), "probe set")
        for row in probes:
            if kind == "ready":
                check(row["fp32_diff"]==row["bf16_diff"]==0, "weight preparation")
            elif kind == "tt":
                check(row["cast_included"] and row["cast_diff"]==row["fp32_diff"]==row["bf16_diff"]==0,
                      "CPU transformation")
            else:
                check(row["unequal"]==0, "GPU product")
            for k, times in row.items():
                if k.endswith("_ms"):
                    check(len(times)==2 and all(math.isfinite(t) and t>0 for t in times), "timing pair")
    for p in plans:
        for mode, hashes in p["sha_by_mode"].items():
            if mode not in p["methods"][:2]:
                name = mode.split("-")[0]
                build = widths[name][0] if name in widths else aliases.get(name, name)
                check(data["builds"][build]["programs"] == hashes, "benchmark binary")
                if build != name:
                    first = mode.replace(name, build, 1)
                    for key in ("metal","sha_by_mode"):
                        check(p[key][mode] == p[key][first], "different build for repeat or width change")
                    flags = p["env"][first].copy()
                    if name in widths:
                        _, gate, down = widths[name]
                        flags.update(OS_FF_GATE=str(gate), OS_FF_DOWN=str(down))
                    check(p["env"][mode] == flags, "changed repeat or width")
    prior = next(p for p in plans if p["n"] == 32704)
    old = prior["methods"][1]
    check(set(data["layers"])==set(stages), "layer coverage")
    for tag, name in stages.items():
        info = data["layers"][tag]
        binary = (prior["sha_by_mode"][old] if name=="daytrim" else data["builds"][name]["programs"])[0]
        check(info["binary_sha256"]==binary and info["metal_sha256"]==prior["metal"][old]
              and info["env"]==prior["env"][old] and info["mode"]==name+"-attnclip-768"
              and info["n"]==32704 and info["swapouts_pages"]==0
              and info["prompt_sha256"]==ff["audit"]["PROMPTS"][32704,"tune"], "layer settings")
        rows = info["rows_ms"]
        check(len(rows)==6 and all(set(row)==set(rows[0]) and min(row.values())>=0 and
                                   math.isclose(sum(row.values()), 2*row["total"]) for row in rows),
              "stage durations")
        check(info["median_ms"] == {k:round(median(x[k] for x in rows[1:]),2) for k in rows[0]},
              "layer medians")
    print("Replayed", len(variants), "matrix builds,", len(data["cpu"]), "CPU cases and",
          len(stages), "layer profiles.")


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
