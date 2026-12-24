"""Cross-check the two synchronization replays and reject altered records in memory.

python3 -I -B -S sync_test.py SYNC MM FF PIN
"""
from copy import deepcopy
from math import isclose
from pathlib import Path
import runpy
import sys


here = Path(__file__).resolve().parent
main = runpy.run_path(str(here / "ff_verify.py"), init_globals={"study": "sync"})
other = runpy.run_path(str(here / "sync_check.py"))
load = other["load"]


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def compare(folder, primary, independent):
    require(primary["status"] == "verified" and primary["memory_recomputed"], "incomplete comparison")
    require(load(folder, "verified.json") == primary, "stale main report")
    if (folder / "independent.json").exists():
        require(load(folder, "independent.json") == independent, "stale independent report")
    require(independent["matched_predictions"] == 2048 and independent["matched_audit_predictions"] == 128
            and independent["excluded_prior_prompts"] == 16, "wrong sample size")
    for n, group in independent["lengths"].items():
        result = primary["lengths"][n]
        pair = result["paired"]
        require(result["methods"] == group["methods"] and pair["documents"] == 4
                and pair["positions"] == group["predictions"], n + " pairing")
        for i, method in enumerate(group["methods"]):
            metrics = pair["metrics"][method]
            for key, source in (("mean_ttft_s", "ttft_s"), ("median_decode_tps", "median_tps"),
                                ("mean_engine_s", "engine_s"), ("max_peak_gib", "peak_gib")):
                require(metrics[key] == group[source][i], f"{n} {method} {key}")
            require(metrics["exact"] == group["exact"] and metrics["correct"] == group["correct"]
                    and metrics["requested"] == 21, n + " scores")
            require(result["audits"][method]["active_bytes"] == group["cache_bytes"], n + " cache size")
        for key, source in (("saved_pct", "saved_vs_original_pct"),
                            ("saved_vs_incumbent_pct", "saved_vs_prior_pct"),
                            ("saved_vs_incumbent_s", "saved_vs_prior_s"),
                            ("faster_than_incumbent", "faster_than_prior")):
            require(isclose(pair[key], group[source], abs_tol=1e-10), f"{n} {key}")
        for gate in ("under_12_gib", "saved_35_pct", "saved_40_pct"):
            require(result["gates"][gate] == group[gate], f"{n} {gate}")


def test(folder, mm, ff, pin):
    plans = load(folder, "plans.json")
    trials = load(folder, "trials.json")
    memory = load(folder, "memory.json")
    history = other["history"](mm, ff)

    def reject(case, data, rows, counters, fingerprint):
        try:
            other["verify_data"](data, rows, counters, fingerprint, *history)
        except other["Invalid"]:
            return
        raise AssertionError("Independent replay accepted " + case)

    compare(folder, main["archive"](folder, pin), other["verify_data"](plans, trials, memory, pin, *history))
    print("Both replays agree on the held-out triples, scores, memory, timing and target decisions.")

    p = next(p for p in plans if p["n"] == 32704)
    block = "holdout-01-32704"
    shared = ("last token", "cache", "missing", "duplicate", "order", "swap", "reuse",
              "sample count", "peak", "elapsed", "score", "prompt", "binary", "flags")
    for case in shared:
        rows = deepcopy(trials)
        traces = memory["traces"].copy()
        prefix = "audit-00-32704" if case == "cache" else block
        r = next(r for r in rows if r["id"] == prefix + "-" + p["methods"][2])
        key = r["id"] if r["id"] in traces else "sync/" + r["id"]
        if case == "last token":
            r["token_ids"][-1] = (r["token_ids"][-1]+1) % 151936
            r["tokens_sha256"] = other["digest"](r["token_ids"])
        elif case == "cache":
            r["cache_sha256"] = "0"*64
        elif case == "missing":
            rows.remove(r)
            del traces[key]
        elif case == "duplicate":
            rows.append(r)
        elif case == "order":
            prior = next(x for x in rows if x["id"] == block + "-" + p["methods"][1])
            prior["created_unix"], r["created_unix"] = r["created_unix"], prior["created_unix"]
        elif case == "swap":
            r["swapouts_pages"] = 1
        elif case == "reuse":
            r["reused_tokens"] = 1
        elif case == "sample count":
            traces[key] = traces[key][1:]
        elif case == "peak":
            r["peak_gib"] += .25
        elif case == "elapsed":
            r["engine_seconds"] += .5
        elif case == "score":
            r["exact_answer"] = not r["exact_answer"]
        elif case == "prompt":
            r["prompt_sha256"] = "0"*64
        elif case == "binary":
            r["binary_sha256"] = "0"*64
        elif case == "flags":
            r["env"]["OS_FF_SPEED"] = "split"
        counters = dict(memory, traces=traces)
        try:
            result = main["verify"](plans, rows, counters, pin)
            require(result["status"] != "verified", "Main replay accepted " + case)
        except main["Invalid"]:
            pass
        reject(case, plans, rows, counters, pin)
    print(f"Both replays rejected {len(shared)} altered comparisons.")

    # A common substitution across all three runs evades a pairwise comparison.
    for study, prompts in history[1].items():
        rows = deepcopy(trials)
        for r in rows:
            if r["block"] == block:
                r["prompt_sha256"] = min(prompts)
        reject("reused " + study + " holdout", plans, rows, memory, pin)
    # Rehashing an internally consistent sync plan must not replace the MM controls.
    for n in other["PRIOR"]:
        changed, rows = deepcopy(plans), deepcopy(trials)
        plan = next(s for s in changed if s["n"] == n)
        prior = plan["methods"][1]
        replacement = other["digest"](["substitute", n])
        plan["sha_by_mode"][prior][0] = replacement
        for r in rows:
            if r["n"] == n and r["mode"] == prior and r["phase"] != "audit":
                r["binary_sha256"] = replacement
        reject("replaced control", changed, rows, memory, other["digest"](changed))
    print("The independent replay rejected two prior prompt substitutions and two replaced control builds.")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("Usage: sync_test.py SYNC MM FF PIN")
    test(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
