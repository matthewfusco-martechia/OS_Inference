"""Read-only replay of the architecture comparison, independent of ff_verify.

python3 -I -B -S arch_check.py ARCH --sync SYNC --mm MM --ff FF --plans-sha256 PIN

Use the externally recorded digest of the full architecture plan list. Only
the new matched triples enter the latency and memory comparisons. A valid
archive can miss the 60% target or regress against the previous build.
"""
import argparse
import json
from math import isclose
from pathlib import Path
import re
import runpy
import sys


sync = runpy.run_path(str(Path(__file__).with_name("sync_check.py")))
replay = sync["replay"]
Invalid, check, load = replay["Invalid"], replay["check"], replay["load"]
digest, unique, sha = replay["digest"], replay["unique"], replay["sha"]
SYNC_SHA = "34479e00a020d52a4b88ad39d8ccb0c7c8ff4836db38ed79b08117c371041978"
PRIOR = {8192: (2, "daysyncsb-attnrectc-1472"), 32704: (1, "daymmttb-attnclip-768")}
SEED = 20865743
TARGETS = (35, 40, 60)


def history(previous, mm, ff):
    """Validate the 24 earlier holdouts, allowing only shared tune/audit inputs."""
    matrix, old = sync["history"](mm, ff)
    plans = sync["registration"](load(previous, "plans.json"), SYNC_SHA, matrix)
    rows = unique((r["id"], r) for r in load(previous, "trials.json"))
    seen = set(old["ff"] | old["mm"])
    for n in PRIOR:
        replay["section"](plans[n], rows, seen)
    check(all(r["phase"] in ("tune", "audit") for r in rows.values()), "extra sync holdout")
    seen.difference_update(prompt for prompt, _ in replay["FIXED"].values())
    check(len(seen) == 24, "missing prior prompts")
    return plans, frozenset(seen)


def registration(plans, pin, previous):
    check(sha(pin) and digest(plans) == pin, "architecture plan digest")
    current = unique((p["n"], p) for p in plans)
    check(current.keys() == PRIOR.keys() and all(type(n) is int for n in current), "plan lengths")
    builds = {}
    for n, p in current.items():
        slot, prior = PRIOR[n]
        check(previous[n]["methods"][slot] == prior, "sync predecessor")
        check(type(p["seed"]) is int and p["seed"] == SEED and
              replay["compact"](p["order"]) == replay["compact"](replay["ORDER"]), "seed or order")
        methods = p["methods"]
        check(len(methods) == 3 and methods[:2] == ["original", prior], "wrong controls")
        names = methods + p["screens"]
        check(len(set(names)) == len(names), "repeated method")
        for key in ("sha_by_mode", "metal", "env"):
            check(set(p[key]) == set(names), "incomplete registration")
            for control in methods[:2]:
                check(p[key][control] == previous[n][key][control], "changed control " + key)
        for name in names:
            if name != "original":
                check(re.fullmatch("day[a-z0-9]+-" + prior.split("-", 1)[1], name)
                      and p["env"][name] == p["env"][prior], "changed schedule or flags")
            build = name.split("-")[0]
            normal, diagnostic = p["sha_by_mode"][name]
            metal = p["metal"][name]
            check(sha(normal) and sha(diagnostic) and normal != diagnostic, "executable fingerprints")
            check(metal.keys() == p["metal"]["original" if name == "original" else prior].keys()
                  and all(map(sha, metal.values())), "Metal fingerprints")
            identity = normal, diagnostic, metal
            check(builds.setdefault(build, identity) == identity, "inconsistent build registration")
    return current


def verify_data(plans, trials, counters, pin, previous, old):
    current = registration(plans, pin, previous)
    rows = unique((r["id"], r) for r in trials)
    check(counters["columns"] == replay["COLUMNS"], "memory columns")
    traces = unique((k.removeprefix("arch/"), v) for k, v in counters["traces"].items())
    check(traces.keys() == {k for k, r in rows.items() if r["ok"] is True}, "memory coverage")
    stamps = set()
    for name, values in traces.items():
        check(re.fullmatch("[a-z0-9-]+", name), "trial ID")
        r = rows[name]
        check(type(r["created_unix"]) is int and r["created_unix"] not in stamps, "trial clock")
        stamps.add(r["created_unix"])
        replay["memory"](r, values)
        if r["mode"] == "original":
            check(not {"agrees", "ref_id", "ref_peak", "ref_ttft", "saving_pct"}.intersection(r),
                  "self-referencing control")

    # section consumes a local index. No trial or historical record is modified.
    seen = set(old)
    check(len(seen) == 24, "incomplete prompt history")
    lengths = {}
    for n in PRIOR:
        stats = replay["section"](current[n], rows, seen)
        original, _, candidate = stats["ttft_s"]
        limit = .4 * original
        stats.update(limit60_s=limit, seconds_to_60=candidate-limit, saved_60_pct=candidate <= limit)
        for pct in TARGETS:
            stats[f"combined_{pct}"] = stats["under_12_gib"] and stats[f"saved_{pct}_pct"]
        lengths[str(n)] = stats
    for label, r in rows.items():
        mode, phase, n = r["mode"], r["phase"], r["n"]
        p = current[n]
        check(phase in ("tune", "audit") and mode in p["screens"] and type(r["ok"]) is bool
              and label == f"{phase}-00-{n}-{mode}", "unexpected extra trial")
        if r["ok"]:
            replay["fields"](r, env=p["env"][mode], metal_sha256=p["metal"][mode],
                             binary_sha256=p["sha_by_mode"][mode][int(phase == "audit")],
                             prompt_sha256=replay["FIXED"][n, phase][0], swapouts_pages=0, reused_tokens=0)
    return dict(study="arch", plans_sha256=pin, sync_plans_sha256=SYNC_SHA,
                mm_plans_sha256=sync["MM_SHA"], ff_plans_sha256=replay["FF_SHA"],
                excluded_prior_prompts=len(old), excluded_screens=len(rows),
                matched_predictions=sum(s["predictions"] for s in lengths.values()),
                matched_audit_predictions=sum(s["audit_predictions"] for s in lengths.values()),
                ttft_and_peak_no_regression=all(s["ttft_no_regression"] and s["peak_no_regression"]
                                                for s in lengths.values()),
                gates={f"combined_{pct}": all(s[f"combined_{pct}"] for s in lengths.values())
                       for pct in TARGETS}, lengths=lengths)


def compare(report, result, trials):
    """Compare the saved primary report only after deriving the independent result."""
    check(report["status"] == "verified" and report["memory_recomputed"] is True
          and report["plans_sha256"] == result["plans_sha256"], "main archive status")
    check(report["completed"] == sum(r["ok"] for r in trials)
          and report["failures"] == sorted(r["id"] for r in trials if not r["ok"])
          and report["process_samples"] == sum(r["samples"] for r in trials if r["ok"]),
          "main archive coverage")
    check(report["lengths"].keys() == result["lengths"].keys()
          and replay["compact"](report["gates"]) == replay["compact"](result["gates"]), "overall gates")
    for n, stats in result["lengths"].items():
        section = report["lengths"][n]
        pair = section["paired"]
        methods = stats["methods"]
        check(section["status"] == "verified" and section["methods"] == methods
              and pair["documents"] == 4 and pair["positions"] == stats["predictions"]
              and set(pair["metrics"]) == set(methods), n + " matched triples")
        for index, name in enumerate(methods):
            metrics = pair["metrics"][name]
            for key, source in (("mean_ttft_s", "ttft_s"), ("median_decode_tps", "median_tps"),
                                ("mean_engine_s", "engine_s"), ("max_peak_gib", "peak_gib")):
                check(metrics[key] == stats[source][index], n + " " + key)
            check(metrics["exact"] == stats["exact"] and metrics["correct"] == stats["correct"]
                  and metrics["requested"] == 21, n + " scores")
            audit = section["audits"][name]
            check(audit["active_bytes"] == stats["cache_bytes"] and audit["predictions"] == 64
                  and (audit["status"] == "reference" if index == 0 else
                       audit["status"] == "match" and audit["cache_match"] is True and audit["matched"] == 64),
                  n + " cache audit")
        for key, source in (("saved_pct", "saved_vs_original_pct"),
                            ("saved_vs_incumbent_pct", "saved_vs_prior_pct"),
                            ("saved_vs_incumbent_s", "saved_vs_prior_s"),
                            ("faster_than_incumbent", "faster_than_prior")):
            check(isclose(pair[key], stats[source], rel_tol=1e-12, abs_tol=1e-10), n + " " + key)
        gates = section["gates"]
        check(gates["under_12_gib"] is stats["under_12_gib"], n + " memory gate")
        for pct in TARGETS:
            for key in (f"saved_{pct}_pct", f"combined_{pct}"):
                check(gates[key] is stats[key], n + " " + key)


def verify(folder, previous, mm, ff, pin):
    trials = load(folder, "trials.json")
    result = verify_data(load(folder, "plans.json"), trials, load(folder, "memory.json"),
                         pin, *history(previous, mm, ff))
    compare(load(folder, "verified.json"), result, trials)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    for name in ("sync", "mm", "ff"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--plans-sha256", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.archive, args.sync, args.mm, args.ff, args.plans_sha256),
                         indent=2, allow_nan=False))
    except Invalid as error:
        sys.exit("INVALID   " + str(error))
    except (OSError, LookupError, ArithmeticError, ValueError, TypeError, AttributeError) as error:
        sys.exit("INVALID   malformed or incomplete archive (" + type(error).__name__ + ")")
