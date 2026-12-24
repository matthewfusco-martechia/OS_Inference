"""Cross-check two independent replays. Mutations stay entirely in memory.

python3 -I -B -S mm_test.py MM_ARCHIVE FF_ARCHIVE PLAN_SHA256
"""
from copy import deepcopy
from pathlib import Path
import runpy
import sys

here = Path(__file__).resolve().parent
first = runpy.run_path(str(here / "ff_verify.py"), init_globals={"study": "mm"})
second = runpy.run_path(str(here / "mm_check.py"))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def compare(folder, prior, pin):
    full = first["archive"](folder, pin)
    require(full["status"] == "verified" and full["memory_recomputed"], "incomplete comparison")
    require(first["load"](folder / "verified.json") == full, "stale main report")
    other = second["verify"](folder, prior, pin)
    require(second["load"](folder, "independent.json") == other, "stale independent report")
    for n, group in other["lengths"].items():
        report = full["lengths"][n]
        paired = report["paired"]
        require(group["predictions"] == paired["positions"], "prediction count")
        for i, method in enumerate(group["methods"]):
            metrics = paired["metrics"][method]
            for key, source in (("mean_ttft_s", "ttft_s"), ("median_decode_tps", "median_tps"),
                                ("mean_engine_s", "engine_s"), ("max_peak_gib", "peak_gib")):
                require(metrics[key] == group[source][i], f"{n} {method} {key}")
            for key in ("exact", "correct"):
                require(metrics[key] == group[key], f"{n} {method} {key}")
        for gate in ("under_12_gib", "saved_35_pct", "saved_40_pct"):
            require(report["gates"][gate] == group[gate], f"{n} {gate}")
    print("Both replay reports match the raw counters, outputs, timing and target decisions.")


def corruptions(folder, prior, pin):
    load = second["load"]
    plans = load(folder, "plans.json")
    original = load(folder, "trials.json")
    memory = load(folder, "memory.json")
    new = next(p["methods"][2] for p in plans if p["n"] == 32704)
    for case in ("token", "cache", "missing", "peak", "swap", "input", "model", "width", "timing"):
        rows = deepcopy(original)
        phase = "audit" if case == "cache" else "holdout"
        row = next(r for r in rows if r["phase"] == phase and r["mode"] == new and r["n"] == 32704)
        if case == "token":
            row["token_ids"][-1] = (row["token_ids"][-1]+1) % 151936
            row["tokens_sha256"] = second["digest"](row["token_ids"])
        elif case == "cache":
            row["cache_sha256"] = "0"*64
        elif case == "missing":
            rows.remove(row)
        elif case == "peak":
            row["peak_gib"] *= .9
        elif case == "swap":
            row["swapouts_pages"] = 1
        elif case == "input":
            row["prompt_sha256"] = "0"*64
        elif case == "model":
            row["binary_sha256"] = "0"*64
        elif case == "width":
            row["env"]["OS_FF_GATE"] = "0"
        elif case == "timing":
            row["ttft_s"] *= .9
        try:
            state = first["verify"](plans, rows, memory, pin)
            require(state["status"] != "verified", f"main replay accepted {case}")
        except first["Invalid"]:
            pass
        def read(parent, name):
            if parent == folder:
                return {"plans.json": plans, "trials.json": rows, "memory.json": memory}[name]
            return load(parent, name)
        namespace = second["verify"].__globals__
        namespace["load"] = read
        try:
            second["verify"](folder, prior, pin)
        except second["Invalid"]:
            continue
        else:
            raise AssertionError(f"independent replay accepted {case}")
        finally:
            namespace["load"] = load
    print("Both replays rejected all nine altered archives.")


if __name__ == "__main__":
    args = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    compare(*args)
    corruptions(*args)
