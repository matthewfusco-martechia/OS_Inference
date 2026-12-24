"""Collect on the M4 with --collect from pbench, or replay the published build checks."""
import json
import runpy
from pathlib import Path
from hashlib import sha256
from statistics import median
import argparse

here = Path(__file__).resolve().parent
ff = runpy.run_path(str(here/"ff_evidence.py"))
read, check, sha = ff["read"], ff["check"], ff["file_hash"]


def gather(root, modes):
    builds = {}
    for name in modes:
        src = Path("source"+name)
        tests = [json.loads(x.split(" ",1)[1]) for x in (src/"hidden.log").read_text().splitlines()
                 if x.startswith(("ARCHSHORT ", "ARCHLONG "))]
        builds[name] = dict(files={k:sha(src/k) for k in ff["sources"]},
                            programs=[sha(Path(name+suffix)/"oscilla") for suffix in ("","diag")],
                            tests=tests)
    return dict(builds=builds, profiles={key:read(root/f"profile-{key}.json") for key in ("prior","direct")})


def verify(folder, source, collect):
    plans = {p["n"]:p for p in read(folder/"plans.json")}
    modes = {m.split("-")[0]:(m,p) for p in plans.values() for m in p["sha_by_mode"]
             if m not in p["methods"][:2]}
    path = folder/"diagnostics.json"
    data = gather(folder, modes) if collect else read(path)
    check(data["builds"].keys()==modes.keys(), "missing builds")
    base = {k:(source/k).read_text() for k in ff["sources"]}
    for script in ("ff_speed","ff_memory","ff_views","ff_trim"):
        runpy.run_path(str(here/(script+".py")))["stage"](base)
    for name, (mode,p) in modes.items():
        staged = base.copy()
        b = data["builds"][name]
        rows = b["tests"]
        if p["n"]==8192:
            runpy.run_path(str(here/"sync_short.py"))["stage"](staged, joins_only=True)
            narrow = name.startswith("dayarchsb")
            runpy.run_path(str(here/"arch_short.py"))["stage"](staged,narrow=narrow)
            check(len(rows)==1 and rows[0]["tile_n"]==(32 if narrow else 64), "tile check")
            row = rows[0]
            check(row["rows"]==8191 and row["cpu_columns"]==5376 and row["gpu_columns"]==12032
                  and all(row[k]==0 for k in ("gate_diff","up_diff","gpu_activation_diff","bf16_diff","fp32_diff"))
                  and len(row["ms"])==4 and min(row["ms"])>0, "fused output check")
        else:
            runpy.run_path(str(here/"mm_tt.py"))["stage"](staged,pair=True)
            runpy.run_path(str(here/"arch_long.py"))["stage"](staged)
            check([r["workload"] for r in rows]==["front0","middle0","middle1","middle2","suffix0",
                  "query","lastQuery","down","frontResidual","middleResidual"]
                  and all(r["unequal"]==0 for r in rows), "32K output checks")
        check(b["files"]=={k:sha256(v.encode()).hexdigest() for k,v in staged.items()}, "source "+name)
        check(b["programs"]==p["sha_by_mode"][mode] and p["metal"][mode]==p["metal"][p["methods"][1]],
              "executable or shader identity")
    p = plans[32704]
    for key,mode in zip(("prior","direct"),p["methods"][1:],strict=True):
        d = data["profiles"][key]
        check(d["mode"]==mode and d["binary_sha256"]==p["sha_by_mode"][mode][0]
              and d["env"]==p["env"][mode] and d["metal_sha256"]==p["metal"][mode]
              and d["prompt_sha256"]==ff["audit"]["PROMPTS"][32704,"tune"]
              and d["swapouts_pages"]==0, "profile identity")
        rows = d["rows_ms"]
        check(len(rows)==6 and d["median_ms"]=={k:round(median(r[k] for r in rows[1:]),2) for k in rows[0]},
              "profile medians")
    if collect:
        path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print("Verified staged sources, direct comparisons, build identities and paired profiles.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    verify(args.folder, Path("sourcedayp") if args.collect else here, args.collect)
