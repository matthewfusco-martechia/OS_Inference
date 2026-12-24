"""Archive numeric diagnostics on the M4 or verify the published evidence.

Run with --collect from pbench under the same measurement lock. Otherwise
supply an archive directory next to the staged first_read sources on disk.
No model, compiler or AWS client is required for verification.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median

here = Path(__file__).resolve().parent
audit = runpy.run_path(str(here / "ff_verify.py"))
check = audit["check"]
read = audit["load"]
stages = {"dayff": (), "daypanel": ("panels",), "dayviews": ("views",),
          "daytrim": ("views", "trim")}
sources = ("M4Plan.swift", "HiddenPack.swift", "LayerSchedule.swift", "Tiles.swift",
           "AttentionTiles.swift", "SplitWeights.swift", "attention_source.py",
           "check_hidden.swift", "build.sh", "stage.py")
probes = ("baseline", "pair6", "view6", "split6", "split3", "pair3", "repeat")
widths = (5376, 5632)
cpu_pattern = re.compile(r"(\d+) (\d+) (\d+) mode ([0-3]) median_ms ([0-9.]+) workspace (\d+) "
                         r"fp32_diff (-?\d+) bf16_diff (\d+)")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_hashes(src, extra):
    new = {name: (src / name).read_text() for name in sources}
    for operation in ("speed", "memory", *extra):
        runpy.run_path(str(here / f"ff_{operation}.py"))["stage"](new)
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in new.items()}


def numerical(path):
    lines = path.read_text().strip().splitlines()
    for line in lines:
        check(re.fullmatch(r"[A-Za-z0-9 ,\[\]-]+ unequal 0(?: 0)?", line), "invalid numerical check")
    return dict(records=len(lines), ff_records=sum(s.startswith("FFN ") for s in lines),
                differences=0, digest=file_hash(path))


def collect(archive):
    builds = {}
    for name in ("dayj", "dayp", *stages):
        src = Path("source" + name)
        builds[name] = dict(sources={f: file_hash(src / f) for f in sources},
                            binaries=[file_hash(Path(name + ext) / "oscilla") for ext in ("", "diag")],
                            checks=numerical(src / "hidden.log"))
    cpu = []
    for line in (here / "cpu.txt").read_text().splitlines():
        match = cpu_pattern.fullmatch(line)
        check(match, "unrecognized CPU result")
        cpu.append([float(x) if i == 4 else int(x) for i, x in enumerate(match.groups())])
    return dict(builds=builds, widths={str(w):numerical(here / f"check-{w}.log") for w in widths},
                cpu_columns=["m", "n", "k", "mode", "median_ms", "workspace_bytes", "fp32_diff", "bf16_diff"],
                cpu=cpu, profiles={name:read(archive / f"profile-{name}.json") for name in probes})


def verify(archive, data, src):
    plans = audit["manifest"](read(archive / "plans.json"))
    builds = data["builds"]
    check(set(builds) == {"dayj", "dayp", *stages}, "build list")
    check(set(data["widths"]) == set(map(str, widths)), "partition checks")
    for name, checks in [(k, v["checks"]) for k, v in builds.items()] + list(data["widths"].items()):
        ff_count = 0 if name in ("dayj", "dayp") else 30 + int(name == "daypanel")
        check(checks["differences"] == 0 and checks["ff_records"] == ff_count and
              checks["records"] == (35 if name == "dayj" else 38 + ff_count) and
              audit["is_sha"](checks["digest"]), "numeric checks for " + name)
    check(builds["dayp"]["sources"] == {f:file_hash(src / f) for f in sources}, "source baseline")
    for name, extra in stages.items():
        check(builds[name]["sources"] == stage_hashes(src, extra), "staged sources for " + name)
    for p in plans.values():
        for mode, binary in p["sha_by_mode"].items():
            if mode != "original":
                check(builds[audit["spec"](mode)[0]]["binaries"] == binary, "executable pair")
    check(len(data["cpu"]) == 16, "CPU probe size")
    for i, row in enumerate(data["cpu"]):
        check(row[:3] == [[8191,5504,5120], [4288,5504,5120], [4608,2560,17408], [4288,1472,17408]][i//4]
              and row[3] == i%4 and math.isfinite(row[4]) and row[4]>0 and row[5]>=0, "CPU probe")
        check(row[6] == -1 if row[3] == 3 else row[6]>=0, "FP32 CPU probe")
        check(row[7]>=0 and (row[3] != 0 or row[6:] == [0,0]), "CPU control")
    check(set(data["profiles"]) == set(probes), "missing probe")
    for name in probes:
        profile = data["profiles"][name]
        p = plans[32704]
        build, style, cap = audit["spec"](profile["mode"])
        control = name in ("baseline", "repeat")
        expected = "dayp" if control else ("dayff" if name == "pair6" else "dayviews")
        six = name.endswith("6")
        flags = {} if control else {
            "OS_FF_SPEED": "split" if name.startswith("split") else "pair",
            "OS_FF_TAIL_BLOCKS": "6" if six else "3", "OS_FF_DELAY_DOWN":"1",
            "OS_FF_RESIDUAL":"1", "OS_FF_SCRATCH_MIB":"0" if six else "112"}
        check(profile["n"] == 32704 and style == "attnclip" and build == expected and
              cap == (128 if six else 768) and flags == profile["env"], "profile mode")
        check(profile["binary_sha256"] == builds[build]["binaries"][0] and
              profile["metal_sha256"] == p["metal"][p["methods"][1]], "profile build")
        check(profile["prompt_sha256"] == audit["PROMPTS"][32704, "tune"] and
              profile["swapouts_pages"] == 0, "profile input")
        rows = profile["rows_ms"]
        check(len(rows) == 5 and all(set(r) == set(rows[0]) for r in rows), "layer sample")
        for r in rows:
            check(all(math.isfinite(v) and v >= 0 for v in r.values()) and
                  math.isclose(sum(r.values()), 2*r["total"]), "stage sum")
        check(profile["median_ms"] == {k:round(median(r[k] for r in rows[1:]), 2) for k in rows[0]},
              "layer median")
    print("Reproduced four source transformations and checked the kernel, CPU and layer records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--collect", action="store_true")
    ns = parser.parse_args()
    target = ns.archive / "diagnostics.json"
    data = collect(ns.archive) if ns.collect else read(target)
    verify(ns.archive, data, Path("sourcedayp") if ns.collect else here)
    if ns.collect:
        target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
