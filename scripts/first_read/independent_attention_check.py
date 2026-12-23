"""Read-only, stdlib-only check of the six archived attention2 files.

Usage: python3 -I -B -S independent_attention_check.py <archive>
The plan hashes were captured before completion. The fresh input hash covers
the eight prompt hashes independently regenerated on the benchmark host.
This verifies recorded data, not execution history, raw memory traces or the
model itself. Never print input text, answers, file paths or child errors.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median
import sys


TASKS = ("dictionary", "logbook", "program", "routing")
ORDER = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1]]
METHODS = {
    8192: ["original", "dayj-attnrectc-1536", "dayo-attnstitchb-1536"],
    32704: ["original", "dayf-attnlean-1536", "dayp-attnclip-768"],
}
SCREENS = {
    8192: ["daym-attnmerge-1536", "dayn-attnmerge-1536", "dayn-attnready-1536",
           "dayn-attnstripe-1536", "dayo-attnstitch-1536", "dayo-attnstitchb-1536"],
    32704: ["daym-attnpre-1280", "dayn-attnfitb-1024", "dayn-attnfitb-512", "dayp-attnclip-768"],
}
FAILED = "tune-00-8192-daym-attnmerge-1536"
PLAN_SHA = {
    8192: "0b8f79cd1b1b764424cc4f7fe6a1729690f5dd632e8c67faac7b82b8549e69f4",
    32704: "d37df7ef54da698128ce14c60bc8891731e10d7fe2a685048ccd61c4224d9ac5",
}
FRESH_SHA = "23d3643d8756abd6e4b26c60bbd64cb30f4dd31c49ffa1d0c076f734b18ac9c7"
# Published day1 controls, ordered as routing audit, logbook, dictionary.
CONTROL_SHA = {
    8192: ["fd49ec61f1bae14e9a00f87f9d314a30188010ca1e7c55a9c05c2fbbf30e27c2",
           "4a9f544d41ea5ff3853a901036b0e268400af587eb6aacc9586978f6eadd7f8f",
           "08f7ac592ac22ba02f6fc882220f3b34bef29d29645f7b2391fc10ce4008ea45"],
    32704: ["68022f71ce6412be32c126127aaf552eb3add93b8229bc06b3627ff703dd1caf",
            "0ffe165f7c3e9b1df65384c0f2771fa85dfaefa561a4368e6eb1a52fd8e333fa",
            "5caf3d632454bf4d2358ee7eacb43df50cab9a9ac23807442c011d4561c60119"],
}
CONTROL_TOKEN_SHA = {
    8192: ["a2656f47083ee645af1cb5c02e0eb72a4b6eb361d6177dc65b84b0fca48df377",
           "45df99dc3166e41958fce23bd58f5d2f904eb7f4c0f4a64373b4ff63c30bd15d",
           "ee6cf5642a5be2304e34d8bb1fe9dc12b180839fa3bacce228c832307b06cf73"],
    32704: ["d91887560575a2d4c48cd08f3d5d723cf6139daa92b514aa3fbda21844d7693e",
            "141ecbe56765a9393ef2e0cf116f35f7a0c62840d020a26538af3ae4c18a6590",
            "9c773d7020fe175aa2688771a12da9a242b7d5ac8f7b2416cfebed0e501d6c29"],
}
CACHE_SHA = {
    8192: "7ac8dffff1f78744701160835ca4f480b1a74ade62705bcec2b47dbc6040b87b",
    32704: "4b2b7e83e3bba6f39d608fcc6a6e08a6be18e8aa2ed7cdd2911d35a44961d16b",
}
KV_BYTES = 40 * 8 * 2 * (64 + 4 + 4)
MLX = "f7184693987515412daf57f0fc2f4e2066a57524"


class Invalid(Exception):
    pass


def check(condition, why):
    if not condition:
        raise Invalid(why)


def unique(items):
    pairs = list(items)
    result = dict(pairs)
    check(len(pairs) == len(result), "duplicate key or trial")
    return result


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def compare(got, expected, label):
    """Require exact structure, including distinct booleans, except for rounding."""
    if isinstance(expected, float):
        check(finite(got) and math.isclose(expected, got, rel_tol=1e-12, abs_tol=1e-12), label)
    elif isinstance(expected, dict):
        check(type(got) is dict and got.keys() == expected.keys(), label + " fields")
        for key, value in expected.items():
            compare(got[key], value, label + "." + key)
    elif isinstance(expected, list):
        check(type(got) is list and len(got) == len(expected), label + " count")
        for i, value in enumerate(expected):
            compare(got[i], value, f"{label}[{i}]")
    else:
        check(type(got) is type(expected) and got == expected, label)


def fields(row, **expected):
    for key, value in expected.items():
        compare(row[key], value, row["id"] + "." + key)


def targets(task, seed):
    rng = random.Random(seed)
    if task == "program":
        x, y = rng.sample(range(3, 19), 2)
        scale, offset = rng.randint(2, 6), rng.randint(1, 5)
        return [str(x * scale + offset + y * scale + offset)]
    routing = task == "routing"
    codes = rng.sample(range(100000, 1000000), 16 if routing else 8)
    if routing:
        codes = [codes[k + rng.randrange(2)] for k in range(0, 16, 2)]
    return [str(codes[k]) for k in rng.sample(range(8), 4 if routing else 8)]


def predictions(row, count):
    label = row["id"]
    ids, answer = row["token_ids"], row["answer"]
    check(type(ids) is list and len(ids) == count and
          all(type(v) is int and 0 <= v < 151936 for v in ids), label + " predictions")
    check(isinstance(answer, str) and answer == answer.strip(), label + " visible answer")
    stop = next((k for k, v in enumerate(ids) if v in (151643, 151645)), count)
    # Qwen encodes each decimal digit separately. This needs no vocabulary file.
    digits = "".join(str(v - 15) for v in ids[:stop] if 15 <= v <= 24)
    check(digits == re.sub("[^0-9]", "", answer), label + " visible digits")
    if all(15 <= v <= 24 or v == 220 for v in ids[:stop]):
        visible = "".join(" " if v == 220 else str(v - 15) for v in ids[:stop])
        check(visible.strip() == answer, label + " visible numbers")
    wanted = targets(row["task"], row["seed"])
    actual = [answer] if len(wanted) == 1 else re.findall(r"(?<!\d)\d{6}(?!\d)", answer)
    fields(row, prediction_count=count, tokens_sha256=digest(ids), expected=wanted,
           exact_answer=answer.split() == wanted,
           correct_positions=sum(x == y for x, y in zip(actual, wanted)))


def measurement(row, count, archived):
    label = row["id"]
    for key in ("created_unix", "seconds", "ttft_s", "first_text_s", "generation_seconds",
                "engine_seconds", "decode_tps", "late_gib", "peak_gib"):
        check(finite(row[key]) and row[key] > 0, label + "." + key)
    check(row["ttft_s"] <= row["first_text_s"] <= row["engine_seconds"] < row["seconds"],
          label + " elapsed times")
    generation = (count - 1) / row["decode_tps"]
    fields(row, generation_seconds=generation, engine_seconds=row["ttft_s"] + generation)
    check(row["late_gib"] <= row["peak_gib"] < 24, label + " sampled memory")
    if not archived:  # Older controls predate process sample counters.
        check(type(row["samples"]) is int and row["samples"] >= 10, label + " samples")
        peak = row["lifetime_peak"]
        check(peak is None or (type(peak) is int and peak > 0), label + " footprint")


def observation(rows, plan, phase, i, mode, builds, archived=False):
    n = plan["n"]
    if phase == "holdout":
        task, seed = TASKS[i], 8632417 + n + i * 193
    elif phase == "audit":
        task, seed = "routing", 827401 + n
    else:
        task, seed = ("logbook", "dictionary")[i], 902033 + n + i * 101
    block = f"{phase}-{i:03}-{n}-{task}" if archived else f"{phase}-{i:02}-{n}"
    label = f"{block}-{mode}"
    check(label in rows, "missing " + label)
    row = rows.pop(label)
    fields(row, block=block, phase=phase, mode=mode, task=task, n=n, seed=seed,
           ok=label != FAILED, decoder="standard")
    build, style, cap = ("ref", "original", "0") if mode == "original" else mode.split("-")
    fields(row, prefill=style)
    if not archived:
        fields(row, build=build, cache_mib=int(cap))
    if label == FAILED:
        check(isinstance(row["error"], str) and row["error"].strip() and
              "ttft_s" not in row and "token_ids" not in row, "invalid failure record")
        return None
    audit = phase == "audit"
    if mode in plan["methods"]:
        fields(row, binary_sha256=plan["sha_by_mode"][mode][int(audit)])
        if not archived:
            fields(row, metal_sha256=plan["metal"][mode])
    if not archived and mode != "original":
        metal = row["metal_sha256"]
        check(type(metal) is dict and set(metal) == {"attention.h", "attention.inc", "gemm.h"} and all(
            re.fullmatch("[a-f0-9]{64}", h) for h in [row["binary_sha256"], *metal.values()]),
            label + " build digests")
        identity = (row["binary_sha256"], metal)
        check(identity == builds.setdefault((build, audit), identity), label + " changed build")
    count = 256 if phase == "holdout" else 64
    groups = 0 if mode == "original" else (1 if n == 8192 else 4)
    pages = (n + count + 1024 + 511) // 512
    fields(row, reused_tokens=0, swapouts_pages=0, mlx_revision=MLX,
           cache_allocated_bytes=pages * 512 * KV_BYTES, split_projections=195 * groups,
           overlapped_attention=39 * groups)
    if audit:
        fields(row, active_bytes=KV_BYTES * n, cache_sha256=CACHE_SHA[n])
    else:
        check("active_bytes" not in row and "cache_sha256" not in row, label + " audit in timing")
    check(re.fullmatch("[a-f0-9]{64}", row["prompt_sha256"]), label + " prompt digest")
    if archived:
        index = 0 if audit else i + 1
        fields(row, prompt_sha256=CONTROL_SHA[n][index], tokens_sha256=CONTROL_TOKEN_SHA[n][index])
    positions = row["record_positions"]
    check(len(positions) == (1 if task == "program" else 8)
          and positions == sorted(set(positions))
          and all(type(x) is int and 0 < x < n for x in positions), label + " positions")
    predictions(row, count)
    measurement(row, count, archived)
    return row


def pair(base, trial):
    fields(trial, **{k: base[k] for k in ("prompt_sha256", "record_positions", "token_ids",
                                        "answer", "correct_positions", "exact_answer")})
    # A trial executed before its original had no reference at launch.
    if base["created_unix"] < trial["created_unix"]:
        fields(trial, agrees=True, ref_id=base["id"], ref_ttft=base["ttft_s"],
               ref_peak=base["peak_gib"], saving_pct=100 * (1 - trial["ttft_s"] / base["ttft_s"]))
    else:
        check(not set(trial).intersection(("agrees", "ref_id", "ref_ttft", "ref_peak", "saving_pct")),
              trial["id"] + " premature comparison")


def series(rows, key):
    return [r[key] for r in rows]


def section(n, triples):
    """Each column describes one method across the same four fresh inputs."""
    cols = list(zip(*triples))
    times = [mean(series(runs, "ttft_s")) for runs in cols]
    peaks = [max(series(runs, "peak_gib")) for runs in cols]
    details = []
    for runs in triples:
        ref = runs[0]
        details.append(dict(task=ref["task"], exact=ref["exact_answer"],
                            positions=ref["correct_positions"], requested=len(ref["expected"]),
                            ids=256, ttft_s=series(runs, "ttft_s"), peaks_gib=series(runs, "peak_gib"),
                            tps=series(runs, "decode_tps")))
    wins = sum(c["ttft_s"] < .7 * a["ttft_s"] for a, _, c in triples)
    return dict(
        methods=METHODS[n], documents=4, predictions=1024, cache_bytes=n * KV_BYTES,
        digest=CACHE_SHA[n], audit_predictions=64, exact=sum(series(cols[0], "exact_answer")),
        ttft_s=times, peak_gib=peaks, median_tps=[median(series(r, "decode_tps")) for r in cols],
        end_to_end_s=[mean(series(r, "engine_seconds")) for r in cols],
        wait_saved_pct=100 * (1 - times[2] / times[0]), past30=times[2] < .7 * times[0],
        seconds_to_30=times[2] - .7 * times[0], seconds_vs_prior=times[1] - times[2],
        peak_saved_vs_prior_gib=peaks[1] - peaks[2],
        peak_saved_vs_prior_pct=100 * (1 - peaks[2] / peaks[1]),
        additional_vs_original_gib=peaks[2] - peaks[0],
        faster_than_prior=sum(c["ttft_s"] < b["ttft_s"] for _, b, c in triples),
        lower_peak_than_prior=sum(c["peak_gib"] < b["peak_gib"] for _, b, c in triples),
        lower_peak_than_original=sum(c["peak_gib"] < a["peak_gib"] for a, _, c in triples),
        over30=wins, details=details)


def three_way(n, runs):
    a, b, c = runs
    return dict(length=n, mode=c["mode"], prior=b["mode"], input=a["block"], task=a["task"],
                matched=256, all_equal=True, original=a["ttft_s"], previous=b["ttft_s"],
                new=c["ttft_s"], original_peak=a["peak_gib"], previous_peak=b["peak_gib"],
                new_peak=c["peak_gib"], visible_exact=series(runs, "exact_answer"),
                elapsed=series(runs, "engine_seconds"),
                order=series(sorted(runs, key=lambda r: r["created_unix"]), "mode"))


def summary_row(key, pairs, stats):
    n, phase, mode = key
    a, b = zip(*pairs)
    before, after = mean(series(a, "ttft_s")), mean(series(b, "ttft_s"))
    initial, peak = max(series(a, "peak_gib")), max(series(b, "peak_gib"))
    prior = stats["peak_gib"][1]
    matched = sum(series(b, "prediction_count"))
    exact = sum(series(b, "exact_answer"))
    wins = sum(y["ttft_s"] < .7 * x["ttft_s"] for x, y in pairs)
    audited = mode in METHODS[n][1:]
    return dict(
        length=n, phase=phase, mode=mode, paired=len(b), ref_s=before, ttft_s=after,
        delta_s=before-after, saving_pct=100 * (before-after) / before, limit_s=.7 * before,
        above30=after < .7 * before, baseline_peak=initial, prior_peak=prior,
        prior_mode=METHODS[n][1], prior_count=4, prior_wait=stats["ttft_s"][1],
        delta_prior_gib=prior-peak, delta_original_gib=initial-peak, slowest_s=max(series(b, "ttft_s")),
        fastest_s=min(series(b, "ttft_s")), wins30=wins, peak=peak, lower_than_prior=peak < prior,
        lower_than_original=peak < initial, native_ref=median(series(a, "decode_tps")),
        native=median(series(b, "decode_tps")), matched=matched, tested=matched, exact_ref=exact,
        exact=exact, audit=audited, rejected=False, eligible=audited, all_above30=wins == len(b),
        inputs=series(b, "id"), reference=series(a, "id"))


def report_check(text, sections, summary):
    def timing(label, times, peaks, exact):
        saving = 100 * (1 - times[2] / times[0])
        return [label, *(f"{x:.3f}" for x in times), f"{saving:.2f}%",
                " / ".join(f"{x:.2f}" for x in peaks), exact]

    expected = []
    for n, stats in sections.items():
        check(f"## {int(n):,} tokens" in text and " / ".join(stats["methods"]) in text,
              "report method labels")
        for d in stats["details"]:
            expected.append(timing(d["task"], d["ttft_s"], d["peaks_gib"],
                                   "Yes" if d["exact"] else "No"))
        expected.append(timing("Mean time and highest peak", stats["ttft_s"], stats["peak_gib"],
                               f'{stats["exact"]}/4'))
    for row in summary:
        if row["phase"] == "tune":
            expected.append([str(row["length"]), row["mode"], "1", f'{row["ttft_s"]:.3f}',
                             f'{row["saving_pct"]:.2f}%', f'{row["peak"]:.2f}', "64/64"])
    actual = [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines()
              if line.startswith("|") and not line.startswith(("|---", "| Input |", "| Tokens |"))]
    compare(actual, expected, "report tables")
    check("- " + FAILED in text.splitlines() and "excluded" in text.lower(), "report exclusion")


def run(folder):
    def load(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"),
                          object_pairs_hook=unique, parse_constant=invalid_number)

    controls = load("controls")
    plans = unique((p["n"], p) for p in load("plans"))
    rows = unique((r["id"], r) for r in load("trials"))
    old = unique((r["id"], r) for r in controls["trials"])
    check(plans.keys() == METHODS.keys(), "plan lengths")
    builds, groups, sections = {}, {}, {}
    fresh, details = [], []

    for n, methods in METHODS.items():
        plan = plans[n]
        check(digest(plan) == PLAN_SHA[n], f"{n} frozen plan digest")
        check(plan["methods"] == methods and plan["order"] == ORDER and plan["seed"] == 8632417,
              f"{n} registered comparison")
        check(plan["sha_by_mode"]["original"] == controls["plan"]["sha_by_mode"]["original"],
              "control identity")
        audit = observation(old, plan, "audit", 0, "original", builds, True)
        log = observation(old, plan, "tune", 0, "original", builds, True)
        observation(old, plan, "tune", 1, "original", builds, True)
        for mode in SCREENS[n]:
            trial = observation(rows, plan, "tune", 0, mode, builds)
            if trial is not None:
                pair(log, trial)
                groups[n, "tune", mode] = [(log, trial)]
        for mode in methods[1:]:
            trial = observation(rows, plan, "audit", 0, mode, builds)
            pair(audit, trial)
            groups[n, "audit", mode] = [(audit, trial)]
        chosen = methods[2]
        screen_time = groups[n, "tune", chosen][0][1]["created_unix"]
        audit_time = groups[n, "audit", chosen][0][1]["created_unix"]
        check(screen_time < audit_time, f"{n} candidate screen order")
        triples, chronology = [], []
        for i, order in enumerate(ORDER):
            runs = [observation(rows, plan, "holdout", i, mode, builds) for mode in methods]
            chronology.extend(runs[j]["created_unix"] for j in order)
            check(audit_time < runs[2]["created_unix"], f"{n} candidate holdout order")
            for trial in runs[1:]:
                pair(runs[0], trial)
                groups.setdefault((n, "holdout", trial["mode"]), []).append((runs[0], trial))
            fresh.append(runs[0]["prompt_sha256"])
            details.append(three_way(n, runs))
            triples.append(runs)
        check(chronology == sorted(set(chronology)), f"{n} measured order")
        sections[str(n)] = section(n, triples)

    check(not rows and not old, "unexpected records")
    check(digest(fresh) == FRESH_SHA, "frozen prompt digests")
    summary = [summary_row(key, groups[key], sections[str(key[0])]) for key in sorted(groups)]
    compare(load("verified"), sections, "verified")
    compare(load("summary"), dict(completed=37, errors=[FAILED], unpaired=[],
                                  summary=summary, three_way=details), "summary")
    report_check((folder / "report.md").read_text(encoding="utf-8"), sections, summary)
    print("PASS   24 held-out runs, 4 new cache audits, 9 screens, 6 frozen controls")
    print("Excluded failed screening run", FAILED)
    for n, s in sections.items():
        times = " / ".join(f"{t:.3f}" for t in s["ttft_s"])
        peaks = " / ".join(f"{p:.2f}" for p in s["peak_gib"])
        print(f'{n}   original / previous / {s["methods"][2]}   TTFT {times} s   '
              f'peak {peaks} GiB   saved {s["wait_saved_pct"]:.2f}%   '
              f'over 30% on {s["over30"]}/4   exact {s["exact"]}/4   '
              '1024 + 64 predictions and active cache matched')


def invalid_number(_):
    raise Invalid("non-finite JSON value")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: independent_attention_check.py <archive>")
    try:
        run(Path(sys.argv[1]))
    except Invalid as error:
        sys.exit("FAIL   " + str(error))
    except (OSError, ValueError, TypeError, LookupError, ArithmeticError, RecursionError) as error:
        sys.exit("FAIL   unreadable or malformed archive (" + type(error).__name__ + ")")
