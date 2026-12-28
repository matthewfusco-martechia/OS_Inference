"""Wait at the runner's actual load check. Preserve every reading, including rejected polls."""
from pathlib import Path
import json
import os
import runpy
import sys
from types import SimpleNamespace

SRC = Path(__file__).resolve().parents[2]/"scripts/first_read"


def gated(path):
    if Path(path) != Path("fastfreshg2/scripts/long_context.py"):
        raise ValueError("Unexpected runner")
    ctx = runpy.run_path(str(path))
    sample = ctx["compare"]["pre_run_load"]

    def quiet():
        with (Path(sys.argv[1])/"readiness.jsonl").open("x") as log:
            for _ in range(150):
                v = sample()
                print(json.dumps(v, allow_nan=False), file=log, flush=True)
                if (v.get("gpu_busy_pct") in range(16) and len(v.get("cpu_idle_pct",[])) == 2
                        and min(v["cpu_idle_pct"])>=65):
                    return v
        raise RuntimeError("GPU or CPU still busy at launch")

    ctx["compare"]["pre_run_load"] = quiet
    return ctx


if __name__ == "__main__":
    run = runpy.run_path(str(SRC/"low_run.py"))["run"]
    run.__globals__["runpy"] = SimpleNamespace(run_path=gated)
    run("m5", Path(sys.argv[1]),sys.argv[2],json.loads(sys.argv[3]))
