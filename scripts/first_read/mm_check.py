"""Independent read-only replay for complete M4 matrix multiplication or FF trials.

python3 -I -B -S mm_check.py MM_ARCHIVE --ff FF_ARCHIVE --plans-sha256 MM_PLAN_SHA
python3 -I -B -S mm_check.py FF_ARCHIVE

The FF digest covers the canonical JSON plans list. The archived plans pin
the original and daytrim controls, never their timing denominators. Each
comparison uses its own four matched holdout triples. Extra screens are
excluded. The exit code checks evidence integrity, not the speed target.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median
import sys


FF_SHA = "2776039939b250c5ff615af632fe5a21953682ce228a13729da0416092931c7f"
PRIOR = {8192: "dayj-attnrectc-1536", 32704: "dayp-attnclip-768"}
TRIM = {8192: "daytrim-attnrectc-1472", 32704: "daytrim-attnclip-768"}
CACHE = {8192: "7ac8dffff1f78744701160835ca4f480b1a74ade62705bcec2b47dbc6040b87b",
         32704: "4b2b7e83e3bba6f39d608fcc6a6e08a6be18e8aa2ed7cdd2911d35a44961d16b"}
# Input and full prediction hashes for the historical controls, reused only as fingerprints.
FIXED = {
    (8192, "tune"): ("4a9f544d41ea5ff3853a901036b0e268400af587eb6aacc9586978f6eadd7f8f",
                     "45df99dc3166e41958fce23bd58f5d2f904eb7f4c0f4a64373b4ff63c30bd15d"),
    (8192, "audit"): ("fd49ec61f1bae14e9a00f87f9d314a30188010ca1e7c55a9c05c2fbbf30e27c2",
                      "a2656f47083ee645af1cb5c02e0eb72a4b6eb361d6177dc65b84b0fca48df377"),
    (32704, "tune"): ("0ffe165f7c3e9b1df65384c0f2771fa85dfaefa561a4368e6eb1a52fd8e333fa",
                      "141ecbe56765a9393ef2e0cf116f35f7a0c62840d020a26538af3ae4c18a6590"),
    (32704, "audit"): ("68022f71ce6412be32c126127aaf552eb3add93b8229bc06b3627ff703dd1caf",
                       "d91887560575a2d4c48cd08f3d5d723cf6139daa92b514aa3fbda21844d7693e"),
}
TASKS = ("dictionary", "logbook", "program", "routing")
ORDER = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1]]
COUNTERS = ("dirty_bytes", "swapped_or_compressed_bytes", "clean_bytes",
            "reclaimable_bytes", "wired_bytes")
COLUMNS = ["process_s", "system_s"] + [k + "_" + v for k in ("total", "mapped") for v in COUNTERS]


class Invalid(ValueError):
    pass


def check(ok, label):
    if not ok:
        raise Invalid(label)


def unique(pairs):
    pairs = list(pairs)
    result = dict(pairs)
    check(len(pairs) == len(result), "duplicate key or record")
    return result


def load(folder, name):
    def real(token):
        value = float(token)
        check(math.isfinite(value), "non-finite value")
        return value

    return json.loads((folder / name).read_text(encoding="utf-8"), object_pairs_hook=unique,
                      parse_float=real, parse_constant=real)


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(compact(value).encode()).hexdigest()


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def fields(r, **values):
    for key, wanted in values.items():
        check(key in r and compact(r[key]) == compact(wanted), r["id"] + " " + key)


def expected(task, seed):
    rng = random.Random(seed)
    if task == "program":
        a, b = rng.sample(range(3, 19), 2)
        return [str((a+b) * rng.randint(2, 6) + 2*rng.randint(1, 5))]
    route = task == "routing"
    values = rng.sample(range(100000, 1000000), 16 if route else 8)
    if route:
        values = [values[i + rng.randrange(2)] for i in range(0, 16, 2)]
    return [str(values[i]) for i in rng.sample(range(8), 4 if route else 8)]


def memory(r, trace):
    label = r["id"]
    check(type(r["samples"]) is int and len(trace) == r["samples"] >= 10, label + " samples")
    last_p = last_s = -1
    peak, late = 0, []
    for point in trace:
        p, s, *counts = point
        check(type(p) in (int, float) and type(s) in (int, float)
              and p > last_p and s > last_s and min(p, s) >= 0, label + " sample clock")
        last_p, last_s = p, s
        check(len(counts) == 10 and all(type(x) is int and x >= 0 for x in counts), label + " bytes")
        d, c, clean, reclaim, wired, md, mc, mclean, mreclaim, mwired = counts
        total, mapped = d-c+clean+reclaim, md-mc+mclean+mreclaim
        check(c <= d and mc <= md and mapped <= total and mwired <= wired, label + " counters")
        gib = max(wired, total - mapped + max(mapped, mwired)) / 2**30
        peak = max(peak, gib)
        if s > r["ttft_s"] + 3:
            late.append(gib)
    check(0 < peak < 24 and r["peak_gib"] == peak, label + " peak")
    check(r["late_gib"] == (median(late[-4:]) if late else None), label + " late memory")


def plans(folder, previous, pin):
    mm = previous is not None
    items = load(folder, "plans.json")
    fingerprint = digest(items)
    check(pin is None or pin == fingerprint, "plan digest")
    if not mm:
        check(fingerprint == FF_SHA, "unrecognized FF plans")
    by_n = unique((p["n"], p) for p in items)
    check(by_n.keys() == TRIM.keys() and all(type(n) is int for n in by_n), "missing lengths")
    for n, p in by_n.items():
        ref, old, new = p["methods"]
        check(ref == "original" and old == (TRIM if mm else PRIOR)[n] and new not in (old, ref),
              "wrong controls")
        check(type(p["seed"]) is int and p["seed"] == (13047139 if mm else 10569031)
              and compact(p["order"]) == compact(ORDER),
              "wrong seed or order")
        if not mm:
            check(new == TRIM[n], "wrong daytrim selection")
            continue
        ff = previous[n]
        for key in ("sha_by_mode", "env", "metal"):
            for m in (ref, old):
                check(p[key][m] == ff[key][m], "control changed " + key)
        style = old.split("-")[1]
        check(re.fullmatch(r"day[a-z0-9]+-" + style + r"-(0|[1-9][0-9]{0,3})", new)
              and int(new.split("-")[-1]) <= 4096, "candidate identifier")
        normal, diag = p["sha_by_mode"][new]
        metal = p["metal"][new]
        check(sha(normal) and sha(diag) and normal != diag and metal.keys() == p["metal"][old].keys()
              and all(map(sha, metal.values())), "candidate fingerprints")
        env = p["env"][new]
        ranges = {"OS_FF_GATE": (4864, 6144), "OS_FF_DOWN": (2240, 2944) if n == 8192 else (1280, 1664)}
        fixed = lambda e: {k: v for k, v in e.items() if k not in ranges}
        check(fixed(env) == fixed(ff["env"][old]), "candidate changed fixed feed-forward settings")
        for key, (lo, hi) in ranges.items():
            if key in env:
                check(re.fullmatch("[0-9]+", env[key]) and lo <= int(env[key]) <= hi
                      and int(env[key]) % 64 == 0, "invalid partition")
    return by_n, fingerprint


def observation(r, p, mode, block, phase, task, seed):
    n = p["n"]
    count = 256 if phase == "holdout" else 64
    build, style, cap = ("ref", "original", "0") if mode == "original" else mode.split("-")
    pair = p["env"][mode].get("OS_FF_SPEED") == "pair"
    products = 0 if mode == "original" else ((4 if pair else 5) if n == 8192 else (17 if pair else 20))
    label = block + "-" + mode
    fields(r, ok=True, n=n, phase=phase, task=task, seed=seed, block=block, mode=mode,
           build=build, prefill=style, decoder="standard", cache_mib=int(cap), env=p["env"][mode],
           binary_sha256=p["sha_by_mode"][mode][int(phase == "audit")], metal_sha256=p["metal"][mode],
           mlx_revision="f7184693987515412daf57f0fc2f4e2066a57524", swapouts_pages=0, reused_tokens=0,
           split_projections=39*products, overlapped_attention=(39 if n == 8192 else 156) if products else 0,
           cache_allocated_bytes=((n+count+1535)//512)*512*46080, prediction_count=count)
    if phase != "holdout":
        prompt_hash, token_hash = FIXED[n, phase]
        fields(r, prompt_sha256=prompt_hash, tokens_sha256=token_hash)
    if phase == "audit":
        fields(r, active_bytes=n*46080, cache_sha256=CACHE[n])
    else:
        check("active_bytes" not in r and "cache_sha256" not in r, label + " instrumented timing")
    pos = r["record_positions"]
    check(sha(r["prompt_sha256"]) and len(pos) == (1 if task == "program" else 8)
          and pos == sorted(set(pos)) and all(type(i) is int and 0 < i < n for i in pos),
          label + " document")
    ids, text = r["token_ids"], r["answer"]
    check(len(ids) == count and all(type(i) is int and 0 <= i < 151936 for i in ids),
          label + " token IDs")
    stop = next((j for j, i in enumerate(ids) if i in (151643, 151645)), count)
    digits = "".join(str(i-15) for i in ids[:stop] if 15 <= i <= 24)
    check(text == text.strip() and digits == re.sub("[^0-9]", "", text), label + " visible digits")
    if all(15 <= i <= 24 or i == 220 for i in ids[:stop]):
        check("".join(" " if i == 220 else str(i-15) for i in ids[:stop]).strip() == text,
              label + " visible answer")
    wanted = expected(task, seed)
    found = [text] if task == "program" else re.findall(r"(?<!\d)\d{6}(?!\d)", text)
    fields(r, expected=wanted, exact_answer=text.split() == wanted, tokens_sha256=digest(ids),
           correct_positions=sum(x == y for x, y in zip(wanted, found)))
    for k in ("ttft_s", "first_text_s", "decode_tps", "generation_seconds", "engine_seconds",
              "seconds", "created_unix", "peak_gib"):
        check(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] > 0, label + " " + k)
    generation = (count - 1) / r["decode_tps"]
    check(r["ttft_s"] <= r["first_text_s"] <= r["engine_seconds"] < r["seconds"]
          and math.isclose(r["generation_seconds"], generation, rel_tol=1e-12)
          and math.isclose(r["engine_seconds"], r["ttft_s"] + generation, rel_tol=1e-12), label + " clock")


def section(p, rows, seen):
    n, methods = p["n"], p["methods"]
    trials, stamps, prep = [], [], []
    specs = [("tune", 0, "logbook", 902033+n), ("audit", 0, "routing", 827401+n)]
    specs += [("holdout", i, task, p["seed"]+n+193*i) for i, task in enumerate(TASKS)]
    for phase, i, task, seed in specs:
        block = f"{phase}-{i:02}-{n}"
        triple = []
        for mode in methods:
            label = block + "-" + mode
            check(label in rows, "missing " + label)
            r = rows.pop(label)
            observation(r, p, mode, block, phase, task, seed)
            triple.append(r)
        a, b, c = triple
        for key in ("prompt_sha256", "record_positions", "token_ids", "answer", "correct_positions",
                    "expected", "exact_answer"):
            check(a[key] == b[key] == c[key], block + " mismatch " + key)
        check(a["prompt_sha256"] not in seen, block + " repeated document")
        seen.add(a["prompt_sha256"])
        if phase == "holdout":
            trials.append(triple)
            stamps.extend(triple[j]["created_unix"] for j in ORDER[i])
        else:
            prep.extend(r["created_unix"] for r in triple)
            check(a["created_unix"] < min(b["created_unix"], c["created_unix"]), block + " reference order")
        for r in (b, c):
            if r["created_unix"] > a["created_unix"]:
                fields(r, agrees=True, ref_id=a["id"], ref_ttft=a["ttft_s"], ref_peak=a["peak_gib"])
                check(math.isclose(r["saving_pct"], 100*(1-r["ttft_s"]/a["ttft_s"]),
                                   abs_tol=1e-10), block + " reported saving")
            else:
                check(not {"agrees", "ref_id", "ref_ttft", "ref_peak", "saving_pct"}.intersection(r),
                      block + " unexpected reference")
    check(stamps == sorted(set(stamps)) and max(prep) < stamps[0], "bad trial order")

    def measure(field, operation):
        return [operation(r[field] for r in group) for group in zip(*trials)]

    times = measure("ttft_s", mean)
    peaks = measure("peak_gib", max)
    tps = measure("decode_tps", median)
    return dict(methods=methods, ttft_s=times, peak_gib=peaks, engine_s=measure("engine_seconds", mean),
                median_tps=tps, predictions=1024, audit_predictions=64, cache_bytes=n*46080,
                exact=sum(t[0]["exact_answer"] for t in trials),
                correct=sum(t[0]["correct_positions"] for t in trials),
                saved_vs_original_pct=100*(1-times[2]/times[0]),
                saved_vs_prior_pct=100*(1-times[2]/times[1]), saved_vs_prior_s=times[1]-times[2],
                peak_saved_vs_prior_gib=peaks[1]-peaks[2], decode_change_tps=tps[2]-tps[1],
                faster_than_prior=sum(t[2]["ttft_s"] < t[1]["ttft_s"] for t in trials),
                ttft_no_regression=times[2] <= times[1], peak_no_regression=peaks[2] <= peaks[1],
                decode_no_regression=tps[2] >= tps[1],
                under_12_gib=peaks[2] < 12, saved_35_pct=times[2] <= .65*times[0],
                saved_40_pct=times[2] <= .6*times[0])


def verify(folder, previous=None, pin=None):
    ff = plans(previous, None, FF_SHA)[0] if previous else None
    current, fingerprint = plans(folder, ff, pin)
    seen = set()
    if previous and (previous / "trials.json").exists():
        seen.update(r["prompt_sha256"] for r in load(previous, "trials.json")
                    if r["phase"] == "holdout" and r["ok"])
    rows = unique((r["id"], r) for r in load(folder, "trials.json"))
    data = load(folder, "memory.json")
    check(data["columns"] == COLUMNS, "memory columns")
    traces = unique((k.split("/", 1)[1] if k.startswith(("ff/", "mm/")) else k, v)
                    for k, v in data["traces"].items())
    check(traces.keys() == {k for k, r in rows.items() if r["ok"] is True}, "memory coverage")
    for label, trace in traces.items():
        check(re.fullmatch("[a-z0-9-]+", label), "trial ID")
        memory(rows[label], trace)
    result = {str(n): section(current[n], rows, seen) for n in TRIM}
    for r in rows.values():
        check(r["phase"] in ("tune", "audit") and r["mode"] in current[r["n"]]["screens"]
              and r["id"] == f'{r["phase"]}-00-{r["n"]}-{r["mode"]}', "unexpected extra record")
    return dict(study="mm" if previous else "ff", plans_sha256=fingerprint,
                matched_predictions=2048, matched_audit_predictions=128,
                ttft_and_peak_no_regression=all(v["ttft_no_regression"] and v["peak_no_regression"]
                                                for v in result.values()),
                excluded_screens=len(rows), lengths=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--ff", type=Path, help="pinned FF control archive for an MM replay")
    parser.add_argument("--plans-sha256", help="external digest of the current plan list")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.archive, args.ff, args.plans_sha256), indent=2, allow_nan=False))
    except Invalid as error:
        sys.exit("INVALID   " + str(error))
    except (OSError, LookupError, ArithmeticError, ValueError, TypeError, AttributeError) as error:
        sys.exit("INVALID   malformed or incomplete archive (" + type(error).__name__ + ")")
