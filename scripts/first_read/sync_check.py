"""Independent, read-only replay of a complete synchronization experiment.

python3 -I -B -S sync_check.py SYNC --mm MM --ff FF --plans-sha256 PIN

PIN is the digest of the canonical synchronization plans list, recorded before
confirmation. Only the new matched triples contribute to performance. Success
means the archive checks passed. The output separately reports regressions and
target decisions.
"""
import argparse
import json
from pathlib import Path
import re
import runpy
import sys


replay = runpy.run_path(str(Path(__file__).with_name("mm_check.py")))
Invalid, check, load = replay["Invalid"], replay["check"], replay["load"]
digest, unique, sha = replay["digest"], replay["unique"], replay["sha"]
MM_SHA = "a464d11988628128dd90dcd789c82e10822587c748f0c766d10fe5b04261b02b"
PRIOR = {8192: (1, "daytrim-attnrectc-1472"), 32704: (2, "daymmttb-attnclip-768")}
SEED = 17480273


def history(mm, ff):
    """Recheck the earlier triples before excluding their 16 holdout inputs."""
    feed, _ = replay["plans"](ff, None, replay["FF_SHA"])
    matrix, _ = replay["plans"](mm, feed, MM_SHA)
    old = {}
    fixed = {prompt for prompt, _ in replay["FIXED"].values()}
    for study, folder, plans in (("ff", ff, feed), ("mm", mm, matrix)):
        rows = unique((r["id"], r) for r in load(folder, "trials.json"))
        seen = set()
        for n in PRIOR:
            replay["section"](plans[n], rows, seen)
        check(all(r["phase"] in ("tune", "audit") for r in rows.values()), "extra historical holdout")
        old[study] = frozenset(seen - fixed)
        check(len(old[study]) == 8, "incomplete historical prompt set")
    check(old["ff"].isdisjoint(old["mm"]), "holdout repeated between FF and MM")
    return matrix, old


def registration(plans, pin, matrix):
    check(sha(pin) and digest(plans) == pin, "synchronization plan digest")
    by_n = unique((p["n"], p) for p in plans)
    check(by_n.keys() == PRIOR.keys() and all(type(n) is int for n in by_n), "plan lengths")
    for n, p in by_n.items():
        slot, previous = PRIOR[n]
        check(matrix[n]["methods"][slot] == previous, "wrong MM predecessor")
        check(type(p["seed"]) is int and p["seed"] == SEED and
              replay["compact"](p["order"]) == replay["compact"](replay["ORDER"]), "seed or order")
        methods = p["methods"]
        check(len(methods) == 3 and methods[:2] == ["original", previous], "wrong control methods")
        names = methods + p["screens"]
        check(len(set(names)) == len(names), "repeated method")
        for key in ("sha_by_mode", "metal", "env"):
            check(set(p[key]) == set(names), "incomplete registration")
            for control in methods[:2]:
                check(p[key][control] == matrix[n][key][control], "changed control " + key)
        style = previous.split("-")[1]
        for mode in names[2:]:
            check(re.fullmatch(r"day[a-z0-9]+-" + style + r"-(0|[1-9][0-9]{0,3})", mode)
                  and int(mode.split("-")[-1]) <= 4096, "invalid schedule")
            normal, audit = p["sha_by_mode"][mode]
            metal = p["metal"][mode]
            check(sha(normal) and sha(audit) and normal != audit, "executable fingerprints")
            check(metal.keys() == p["metal"][previous].keys() and all(map(sha, metal.values())),
                  "Metal fingerprints")
        check(p["env"][methods[2]] == p["env"][previous], "candidate changed feed-forward settings")
    return by_n


def verify_data(plans, trials, counters, pin, matrix, old):
    current = registration(plans, pin, matrix)
    rows = unique((r["id"], r) for r in trials)
    check(counters["columns"] == replay["COLUMNS"], "memory columns")
    traces = unique((name.removeprefix("sync/"), values) for name, values in counters["traces"].items())
    check(traces.keys() == {k for k, r in rows.items() if r["ok"] is True}, "memory coverage")
    stamps = set()
    for name, trace in traces.items():
        check(re.fullmatch("[a-z0-9-]+", name), "invalid record name")
        r = rows[name]
        check(type(r["created_unix"]) is int and r["created_unix"] not in stamps, "trial clock")
        stamps.add(r["created_unix"])
        replay["memory"](r, trace)
        if r["mode"] == "original":
            check(not {"agrees", "ref_id", "ref_peak", "ref_ttft", "saving_pct"}.intersection(r),
                  "self-referencing control")

    # section consumes entries from the local index only. Its prompt set is
    # shared across lengths and seeded with both complete predecessor studies.
    seen = set(old["ff"] | old["mm"])
    check(len(seen) == 16, "missing predecessor prompts")
    results = {str(n): replay["section"](current[n], rows, seen) for n in PRIOR}
    for label, row in rows.items():
        mode, phase, n = row["mode"], row["phase"], row["n"]
        p = current[n]
        check(phase in ("tune", "audit") and mode in p["screens"] and type(row["ok"]) is bool
              and label == f"{phase}-00-{n}-{mode}", "unexpected extra trial")
        if row["ok"]:
            replay["fields"](row, env=p["env"][mode], metal_sha256=p["metal"][mode],
                             binary_sha256=p["sha_by_mode"][mode][int(phase == "audit")],
                             swapouts_pages=0, reused_tokens=0)
    return dict(study="sync", plans_sha256=pin, mm_plans_sha256=MM_SHA, ff_plans_sha256=replay["FF_SHA"],
                excluded_prior_prompts=16, excluded_screens=len(rows),
                matched_predictions=sum(s["predictions"] for s in results.values()),
                matched_audit_predictions=sum(s["audit_predictions"] for s in results.values()),
                ttft_and_peak_no_regression=all(s["ttft_no_regression"] and s["peak_no_regression"]
                                                for s in results.values()),
                lengths=results)


def verify(folder, mm, ff, pin):
    matrix, old = history(mm, ff)
    return verify_data(load(folder, "plans.json"), load(folder, "trials.json"),
                       load(folder, "memory.json"), pin, matrix, old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--mm", required=True, type=Path)
    parser.add_argument("--ff", required=True, type=Path)
    parser.add_argument("--plans-sha256", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.archive, args.mm, args.ff, args.plans_sha256),
                         indent=2, allow_nan=False))
    except Invalid as error:
        sys.exit("INVALID   " + str(error))
    except (OSError, LookupError, ArithmeticError, ValueError, TypeError, AttributeError) as error:
        sys.exit("INVALID   malformed or incomplete archive (" + type(error).__name__ + ")")
