"""Offline replay of the M5 Pro schedule screen.

    python3 -I -B -S schedule_verify.py FOLDER --pin PLAN_SHA256

The earlier, verified low-precision archive supplies the prompt fingerprints,
scores, original and installed predictions, and dictionary KV digests. Each
timing comparison uses only current-session trials at the same power source.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from statistics import mean


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "docs/prefill/low-precision"
ARCHIVE_PIN = "3decef87cc7b7439123254f3acba1a86f3cce006e62420a0c534c51b7c5655c1"
helpers = runpy.run_path(str(HERE / "backend_verify.py"))
memory = runpy.run_path(str(HERE / "memory_samples.py"))
check, parse, fields, positive = (helpers[k] for k in ("check", "parse", "fields", "positive"))
GIB = 2**30
TASKS = ("dictionary", "logbook")
BUILDS = {
    "8192": {"current": "m5extended", "matrix": "m5schedms"},
    "32704": {"current": "m5attnl", "matrix": "m5schedml", "attention": "m5schedal", "combined": "m5schedcl"},
}
DIAGS = {
    "8192": "cac75b5687db8802829927c7c7e76be07939b073d99ecae4277805b7e7acbf01",
    "32704": "3cf681d3a98791c5777487c6761ef6bcd5a03f902e105dc8e981d03f2843583c",
}
TIMING = ("ttft_s", "first_text_s", "decode_tps", "created_unix", "ended_unix", "peak_rss_bytes", "peak_gib")
SCORES = ("token_ids", "tokens_sha256", "correct_positions", "exact_answer")
POWER = ("AC Power", "Battery Power")


def pinned(path, pin):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "changed " + path.name)
    return raw


def digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def archive():
    manifest = pinned(ARCHIVE / "SHA256SUMS", ARCHIVE_PIN).decode().splitlines()
    pins = {name: pin for pin, name in (line.split("  ", 1) for line in manifest)}

    def read(name):
        path = "m5/" + name + ".json"
        return parse(pinned(ARCHIVE / path, pins[path]))

    builds = read("builds")["builds"]
    controls = {}
    for size in BUILDS:
        for task in TASKS:
            current = read(f"{task}-reference-{size}")
            original = read(f"{task}-original-{size}")
            fields(original, "archived original", tokens_sha256=helpers["digest"](original["token_ids"]))
            fields(current, "archived control", seed=523617013 + int(size) + 193*TASKS.index(task),
                   prompt_sha256=original["prompt_sha256"], binary_sha256=builds[size]["reference"]["binary"],
                   **{k: original[k] for k in SCORES})
            controls[size, task] = current
        audit = read(f"audit-original-{size}")
        fields(audit, "archived diagnostic", active_bytes=46080*int(size),
               **{k: controls[size, "dictionary"][k] for k in (*SCORES, "prompt_sha256", "seed")})
        check(digest(audit["cache_sha256"]), "invalid prior cache")
        controls[size, "audit"] = audit
    return builds, controls


def registration(folder, pin, old):
    plan = parse(pinned(folder / "plan.json", pin))
    check(type(plan) is dict and set(plan) == {"builds", "schedule"}, "invalid registration")
    builds = plan["builds"]
    check(type(builds) is dict and builds and set(builds) <= set(BUILDS), "unexpected lengths")
    used = set(DIAGS.values()) | {s["binary"] for specs in old.values() for s in specs.values()}
    order, schedule = {}, []
    for size, names in BUILDS.items():
        if size not in builds:
            continue
        specs = builds[size]
        check(type(specs) is dict, "invalid build list " + size)
        arms = [k for k in names if k in specs]
        check(len(arms) >= 2 and arms[0] == "current"
              and set(specs) == set(arms) | {"audit-" + k for k in arms}, "unexpected arms " + size)
        ref = old[size]["reference"]
        for arm in arms:
            for audit in (False, True):
                spec = specs[("audit-" if audit else "") + arm]
                name = names[arm] + ("diag" if audit else "")
                check(type(spec) is dict and set(spec) == set(ref) and digest(spec["binary"]), "bad build " + name)
                fields(spec, name, build=name, headers={}, settings=ref["settings"])
                if arm == "current":
                    fields(spec, name, binary=DIAGS[size] if audit else ref["binary"])
                else:
                    check(spec["binary"] not in used, "reused binary " + name)
                    used.add(spec["binary"])
        order[size] = arms
        schedule.extend(f"{phase}-{arm}-{size}" for phase in ("audit", *TASKS)
                        for arm in (arms[::-1] if phase == "logbook" else arms))
    fields(plan, "plan", schedule=schedule)
    found = {p.name for p in folder.iterdir() if p.name.startswith(("audit-", "dictionary-", "logbook-"))}
    check(found == {name + ext for name in schedule for ext in (".json", ".clock.json")},
          "missing or unexpected attempt files")
    return builds, order, schedule


def clocks(clock, row, name, previous):
    keys = ("start_unix", "end_unix", "start_uptime_s", "end_uptime_s")
    check(type(clock) is dict and set(clock) == set(keys) | {"start_power", "end_power"}
          and all(positive(clock[k]) for k in keys), name + " invalid clocks")
    power = clock["start_power"]
    check(power in POWER and power == clock["end_power"], name + " unknown or changing power source")
    start, end, up, down = (clock[k] for k in keys)
    gap = (end - start) - (down - up)
    check(down > up and end > start and abs(gap) <= .5, name + " wall/uptime gap")
    check(start >= previous[0] and up >= previous[1], name + " overlapping attempts")
    check(int(start) <= row["created_unix"] and row["ended_unix"] <= end, name + " clocks outside attempt")
    elapsed = row["ended_unix"] - max(start, row["created_unix"])
    check(row["ttft_s"] <= row["first_text_s"] <= elapsed
          and row["ttft_s"] + 63 / row["decode_tps"] <= elapsed, name + " impossible duration")
    return (end, down), power, abs(gap)


def visible(ids):
    stop = next((i for i, token in enumerate(ids) if token in (151643, 151645)), len(ids))
    return ids[:stop]


def load_traces(folder, schedule):
    table = parse((folder / "memory.json").read_bytes())
    check(type(table) is dict and set(table) == {"columns", "traces"}
          and table["columns"] == memory["columns"], "invalid memory columns")
    traces = table["traces"]
    check(type(traces) is dict and set(traces) == {k for k in schedule if not k.startswith("audit-")},
          "missing or extra timed trace")
    return traces


def trace(samples, row, name):
    check(type(samples) is list and len(samples) >= 2, name + " incomplete trace")
    times, estimates = [], []
    for sample in samples:
        check(type(sample) is list and len(sample) == len(memory["columns"])
              and all(positive(x) for x in sample[:2]) and sample[0] == sample[1]
              and sample[0] <= row["ended_unix"] - row["created_unix"], name + " invalid sample clock")
        times.append(sample[0])
        estimates.append(memory["estimated_bytes"](sample))
    gaps = [b-a for a, b in zip(times, times[1:])]
    # The monitor rounds after vm_stat. Individual intervals include variable
    # command latency but no complete sample can precede its scheduled poll.
    check(min(gaps) > 0 and all(t >= .799 + 1.25*i for i, t in enumerate(times)),
          name + " invalid sampling cadence")
    helpers["measurement"](dict(row, resident_samples=estimates, sampled_gib=row["peak_gib"]), name, 0)
    return max(gaps)


def observation(row, name, spec, control):
    phase, arm, size = name.split("-")
    audit = phase == "audit"
    allowed = set(TIMING + SCORES) | {"before"}
    fixed = {k: v for k, v in control.items() if k not in allowed}
    fixed.update(arm="reference" if arm == "current" else "core", binary_sha256=spec["binary"])
    if audit:
        fixed["active_bytes"] = int(size) * 46080
        allowed.add("cache_sha256")
    check(type(row) is dict and set(row) == set(fixed) | allowed, name + " unexpected fields")
    fields(row, name, **fixed)
    if audit:
        check(digest(row["cache_sha256"]), name + " invalid KV digest")
    ids = row["token_ids"]
    check(type(ids) is list and len(ids) == 64 and all(type(i) is int and 0 <= i < 151936 for i in ids),
          name + " invalid predictions")
    fields(row, name, tokens_sha256=helpers["digest"](ids))
    check(type(row["exact_answer"]) is bool and type(row["correct_positions"]) is int
          and 0 <= row["correct_positions"] <= 8, name + " invalid score")
    if visible(ids) == visible(control["token_ids"]):
        fields(row, name, correct_positions=control["correct_positions"], exact_answer=control["exact_answer"])
    if arm == "current":
        fields(row, name, token_ids=control["token_ids"])
    check(type(row["created_unix"]) is int and type(row["peak_rss_bytes"]) is int
          and all(positive(row[k]) for k in TIMING)
          and max(row["peak_rss_bytes"], row["peak_gib"]*GIB) <= row["ram_bytes"], name + " invalid metrics")
    load = row["before"]
    check(type(load) is dict and (not load or set(load) == {"cpu_idle_pct", "gpu_busy_pct"}),
          name + " invalid pre-run fields")
    if load:
        cpu, gpu = load["cpu_idle_pct"], load["gpu_busy_pct"]
        check(type(cpu) is list and len(cpu) == 2 and all(type(x) is int and 0 <= x <= 100 for x in cpu)
              and (gpu is None or type(gpu) is int and 0 <= gpu <= 100), name + " invalid pre-run load")


def matches(a, b):
    return sum(x == y for x, y in zip(a["token_ids"], b["token_ids"]))


def compare(rows, controls, size, arm):
    pairs = {}
    for task in TASKS:
        a, b, old = rows[task, "current"], rows[task, arm], controls[size, task]
        pairs[task] = dict(current_s=a["ttft_s"], candidate_s=b["ttft_s"],
                           current_first_text_s=a["first_text_s"], candidate_first_text_s=b["first_text_s"],
                           current_gib=a["peak_gib"], candidate_gib=b["peak_gib"],
                           matched_predictions=matches(a, b), archived_matches=matches(b, old),
                           current_archived_matches=matches(a, old), saved_s=a["ttft_s"] - b["ttft_s"])
    a, b, old = rows["audit", "current"], rows["audit", arm], controls[size, "audit"]
    cache = a["cache_sha256"] == b["cache_sha256"] == old["cache_sha256"]
    audit = dict(active_bytes=old["active_bytes"], cache_match=cache, current_sha256=a["cache_sha256"],
                 candidate_sha256=b["cache_sha256"], archived_sha256=old["cache_sha256"],
                 matched_predictions=matches(a, b), archived_matches=matches(b, old),
                 current_archived_matches=matches(a, old), current_vs_timed=matches(a, rows["dictionary", "current"]),
                 candidate_vs_timed=matches(b, rows["dictionary", arm]))
    parity = cache and all(r["matched_predictions"] == r["archived_matches"] == r["current_archived_matches"] == 64
                           for r in (*pairs.values(), audit))
    current = mean(p["current_s"] for p in pairs.values())
    candidate = mean(p["candidate_s"] for p in pairs.values())
    peak = max(p["candidate_gib"] for p in pairs.values())
    wins = sum(p["saved_s"] > 0 for p in pairs.values())
    return dict(current_s=current, candidate_s=candidate, saved_pct=100*(current-candidate)/current,
                peak_gib=peak, under_12_gib=peak < 12, faster_on=wins, cache_match=cache, fidelity=parity,
                matched_predictions=sum(p["matched_predictions"] for p in pairs.values()),
                eligible=parity and peak < 12 and wins == 2 and candidate < current, pairs=pairs, audit=audit)


def verify(folder, pin):
    folder = Path(folder)
    old, controls = archive()
    builds, order, schedule = registration(folder, pin, old)
    traces = load_traces(folder, schedule)
    lengths, previous = {}, (0, 0)
    for size, arms in order.items():
        rows, powers, gaps = {}, set(), []
        samples, intervals = 0, []
        for name in schedule:
            phase, arm, length = name.split("-")
            if size != length:
                continue
            spec = builds[size][("audit-" if phase == "audit" else "") + arm]
            row = parse((folder / (name + ".json")).read_bytes())
            clock = parse((folder / (name + ".clock.json")).read_bytes())
            observation(row, name, spec, controls[size, "dictionary" if phase == "audit" else phase])
            if phase == "audit" and arm == "current":
                fields(row, name, cache_sha256=controls[size, "audit"]["cache_sha256"])
            previous, power, gap = clocks(clock, row, name, previous)
            if phase != "audit":
                intervals.append(trace(traces[name], row, name))
                samples += len(traces[name])
            rows[phase, arm] = row
            powers.add(power)
            gaps.append(gap)
        check(len(powers) == 1, "mixed power sources within length " + size)
        power = powers.pop()
        current = [rows[task, "current"] for task in TASKS]
        variants = {arm: compare(rows, controls, size, arm) for arm in arms[1:]}
        lengths[size] = dict(power=power, battery_only=power == "Battery Power", max_abs_clock_gap_s=max(gaps),
                             memory=dict(samples=samples, max_interval_s=max(intervals)),
                             current=dict(build=builds[size]["current"]["build"],
                                          mean_s=mean(r["ttft_s"] for r in current),
                                          peak_gib=max(r["peak_gib"] for r in current)),
                             variants=variants, qualifying=[k for k, v in variants.items() if v["eligible"]])
    return dict(status="verified", device="Apple M5 Pro", plan_sha256=pin, prior_archive_sha256=ARCHIVE_PIN,
                trials=2*len(schedule)//3, audits=len(schedule)//3, lengths=lengths,
                scope="Two timed documents per arm, ordered forwards then backwards. Dictionary KV audits "
                      "are separate. Scores are checked against the pinned controls for matching visible IDs. "
                      "Timed peaks are recomputed from sampled counters. Power snapshots bracket each attempt. Wall and uptime "
                      "durations must agree within 0.5 s. No energy or continuous power measurement.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.pin), indent=2, allow_nan=False))
