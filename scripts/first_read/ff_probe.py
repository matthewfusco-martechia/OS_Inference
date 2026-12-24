"""Profile a few 32K layers on the AWS M4 with the same prompt as screening.

Run under the benchmark lock from qwen, for example
ff_probe.py 5 control:dayp-attnclip-768 paired:dayff-attnclip-128:OS_FF_SPEED=pair
No probe contributes to time-to-first-token, memory or quality acceptance.
"""
import json
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

study = "ff"
if sys.argv[1:2] in (["--mm"], ["--sync"], ["--arch"]):
    study = sys.argv.pop(1)[2:]
setup = runpy.run_path(str(Path(__file__).resolve().with_name("ff_run.py")),
                       init_globals={"study": study})
base = setup["base"]
require = setup["require"]
out = setup["out"]
audit = setup["audit"]


def swap_count():
    text = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=8)
    return int(re.search(r"^Swapouts:\s+(\d+)\.", text, re.M)[1])


def layers(trace, count):
    rows = []
    samples = {}
    for line in trace.splitlines():
        if not line.startswith("CLOCK "):
            continue
        _, label, ns, active, cached = line.split()
        stamp = int(ns)
        if label == "start":
            rows.append({})
            start = stamp
        else:
            row = rows[-1]
            row[label] = row.get(label, 0) + (stamp-last)/1e6
            if label == "merge":
                row["total"] = (stamp-start)/1e6
        last = stamp
        samples[label] = max(samples.get(label, 0), int(active)+int(cached))
    require(len(rows) == count and all("total" in r for r in rows), "Missing complete layers")
    return dict(median_ms={k:round(median(r[k] for r in rows[1:]), 2) for k in rows[-1]},
                rows_ms=rows, max_mlx_bytes=samples)


def main(count, configs):
    require(3 <= count <= 12 and configs, "Need 3 to 12 layers and at least one configuration")
    require(not any(k.startswith("OS_FF_") for k in os.environ), "Unexpected inherited flags")
    api = base.benchmark_api()
    from tokenizers import Tokenizer
    control = setup["read"](out / "tune-00-32704-original.json")
    require(control["ok"], "Missing reference")
    ids, _ = api["prompt"](Tokenizer.from_file("profile/tokenizer.json"), 32704, control["seed"],
                           document=control["task"])
    require(api["compare"]["fingerprint"](ids) == control["prompt_sha256"], "Different document")
    for config in configs:
        tag, mode, *values = config.split(":")
        require(re.fullmatch("[a-z0-9]+", tag), "Bad label")
        target = out / ("profile-" + tag + ".json")
        require(not target.exists() and not (out/"STOP").exists(), "Stopped or existing")
        require(time.time()+390 < int(os.environ["FF_CUTOFF"]), "Booking ending")
        flags = dict(v.split("=", 1) for v in values)
        audit["flags"](flags, 32704)
        _, style, cap = audit["spec"](mode)
        require(style == "attnclip", "Need the 32K schedule")
        binary, metal = setup["identity"](mode, False)
        env = dict(os.environ, OS_LAYER_PROBE=str(count), OS_DAY_PLAN=style, OS_DAY_CACHE=str(cap))
        env.update(flags)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"prompt.json"
            path.write_text(json.dumps(ids))
            swap = swap_count()
            run = subprocess.run([str(binary), "probe", str(path), "--max-tokens", "1", "--kv-bits", "4",
                                  "--grouped-prefill"], capture_output=True, text=True, env=env, timeout=330)
            require(swap_count() == swap, "Swap during probe")
        require("LAYER_PROBE_DONE" in run.stderr, run.stderr[-480:])
        result = dict(mode=mode, env=flags, n=32704, prompt_sha256=control["prompt_sha256"],
                      binary_sha256=base.sha(binary), metal_sha256=metal, swapouts_pages=0,
                      **layers(run.stderr, count))
        base.atomic(target, result)
        print(tag, result["median_ms"], round(max(result["max_mlx_bytes"].values()) / 2**30, 2),
              flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
