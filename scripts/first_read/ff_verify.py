"""Independently verify the fresh M4 feed-forward experiment, without inference.

python3 -I -B -S ff_verify.py ARCHIVE [--json] [--require-complete]
Read plans.json, trials.json and, if supplied, the sanitized memory.json.
Pass --plans-sha256 to check a previously recorded canonical plan-list digest.
No files are changed. Pending trials never establish a performance result.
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


SEED = 10569031
INCUMBENT = {8192: "dayj-attnrectc-1536", 32704: "dayp-attnclip-768"}
CONTROL_FLAGS = {}
FF_PIN = "2776039939b250c5ff615af632fe5a21953682ce228a13729da0416092931c7f"
MM_PIN = "a464d11988628128dd90dcd789c82e10822587c748f0c766d10fe5b04261b02b"
SYNC_PIN = "34479e00a020d52a4b88ad39d8ccb0c7c8ff4836db38ed79b08117c371041978"
ARCH = globals().get("study") == "arch"
if globals().get("study") in ("mm", "sync", "arch"):
    SEED = 13047139
    INCUMBENT = {8192: "daytrim-attnrectc-1472", 32704: "daytrim-attnclip-768"}
    CONTROL_FLAGS = {
        INCUMBENT[8192]: {"OS_FF_SPEED":"split", "OS_FF_GATE":"5376", "OS_FF_DOWN":"2496"},
        INCUMBENT[32704]: {"OS_FF_SPEED":"pair", "OS_FF_TAIL_BLOCKS":"3", "OS_FF_DELAY_DOWN":"1",
                           "OS_FF_RESIDUAL":"1", "OS_FF_SCRATCH_MIB":"112"},
    }
    if globals()["study"] in ("sync", "arch"):
        SEED = 17480273
        flags32 = CONTROL_FLAGS.pop(INCUMBENT[32704])
        INCUMBENT[32704] = "daymmttb-attnclip-768"
        CONTROL_FLAGS[INCUMBENT[32704]] = flags32
    if ARCH:
        SEED = 20865743
        flags8 = CONTROL_FLAGS.pop(INCUMBENT[8192])
        INCUMBENT[8192] = "daysyncsb-attnrectc-1472"
        CONTROL_FLAGS[INCUMBENT[8192]] = flags8
TASKS = ("dictionary", "logbook", "program", "routing")
ORDER = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1]]
MLX = "f7184693987515412daf57f0fc2f4e2066a57524"
KV_BYTES = 40 * 8 * 2 * (64 + 4 + 4)
# The logbook screen and routing audit still use the published generators and
# seeds. Only the prompt hashes are carried forward, never old measurements.
PROMPTS = {
    (8192, "tune"): "4a9f544d41ea5ff3853a901036b0e268400af587eb6aacc9586978f6eadd7f8f",
    (8192, "audit"): "fd49ec61f1bae14e9a00f87f9d314a30188010ca1e7c55a9c05c2fbbf30e27c2",
    (32704, "tune"): "0ffe165f7c3e9b1df65384c0f2771fa85dfaefa561a4368e6eb1a52fd8e333fa",
    (32704, "audit"): "68022f71ce6412be32c126127aaf552eb3add93b8229bc06b3627ff703dd1caf",
}
BYTES = ("dirty_bytes", "swapped_or_compressed_bytes", "clean_bytes",
         "reclaimable_bytes", "wired_bytes")
COLUMNS = ["process_s", "system_s"] + [f"{t}_{b}" for t in ("total", "mapped") for b in BYTES]
REF_FIELDS = {"agrees", "ref_id", "ref_ttft", "ref_peak", "saving_pct"}


class Invalid(ValueError):
    pass


def check(condition, reason):
    if not condition:
        raise Invalid(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def is_sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def load(file):
    def unique(entries):
        data = dict(entries)
        check(len(data) == len(entries), "duplicate JSON key")
        return data

    def real(token):
        value = float(token)
        check(math.isfinite(value), "non-finite JSON value")
        return value

    return json.loads(file.read_text(encoding="utf-8"), object_pairs_hook=unique,
                      parse_float=real, parse_constant=real)


def fields(row, **expected):
    for key, target in expected.items():
        value = row.get(key)
        # JSON distinguishes true from 1, unlike Python's numeric equality.
        if type(target) is float:
            same = number(value) and math.isclose(value, target, rel_tol=1e-12, abs_tol=1e-12)
        else:
            same = canonical(value) == canonical(target)
        check(key in row and same, row["id"] + " " + key)


def spec(mode):
    if mode == "original":
        return "ref", mode, 0
    match = re.fullmatch(r"(day[a-z0-9]+)-([a-z0-9]+)-(0|[1-9][0-9]{0,3})", mode)
    check(match and int(match[3]) <= 4096, "invalid build, style or cache limit")
    return match[1], match[2], int(match[3])


def flags(env, n):
    check(type(env) is dict and all(type(v) is str for v in env.values()), "invalid flags")
    check(env.get("OS_FF_SPEED", "off") in ("off", "split", "pair"), "invalid feed-forward path")
    down = (2240, 2944, 64) if n == 8192 else (1280, 1664, 64)
    limits = {"OS_FF_GATE": (4864, 6144, 64), "OS_FF_DOWN": down,
              "OS_FF_TAIL_BLOCKS": (3, 12, 1), "OS_FF_SCRATCH_MIB": (0, 400, 1),
              "OS_FF_DELAY_DOWN": (0, 1, 1), "OS_FF_RESIDUAL": (0, 1, 1)}
    for key, value in env.items():
        if key != "OS_FF_SPEED":
            check(key in limits and re.fullmatch("0|[1-9][0-9]*", value), "unknown or invalid flag")
            lo, hi, step = limits[key]
            check(lo <= int(value) <= hi and int(value) % step == 0, "invalid " + key)


def manifest(plans):
    check(type(plans) is list, "expected plan list")
    by_length, builds = {}, {}
    for p in plans:
        n, methods = p["n"], p["methods"]
        check(type(n) is int and n in INCUMBENT and n not in by_length, "invalid plan length")
        check(p["seed"] == SEED and type(p["seed"]) is int and canonical(p["order"]) == canonical(ORDER),
              "wrong seed or holdout order")
        check(type(methods) is list and len(methods) in (2, 3) and len(set(methods)) == len(methods)
              and methods[:2] == ["original", INCUMBENT[n]], "wrong or repeated methods")
        hashes = p["sha_by_mode"]
        screens = p.get("screens", [m for m in hashes if m not in methods])
        check(type(screens) is list and len(screens) == len(set(screens))
              and not set(screens).intersection(methods[:2]), "invalid screen list")
        modes = set(methods + screens)
        check(all(type(p[k]) is dict and set(p[k]) == modes for k in ("sha_by_mode", "metal", "env")),
              "incomplete build registration")
        for mode in modes:
            build, style, _ = spec(mode)
            check(mode == "original" or style == spec(INCUMBENT[n])[1], "wrong attention schedule")
            check(build != "daypanel" or n == 8192, "panel length")
            pair, metal, env = hashes[mode], p["metal"][mode], p["env"][mode]
            check(type(pair) is list and len(pair) == 2 and is_sha(pair[0])
                  and (pair[1] is None or (is_sha(pair[1]) and pair[0] != pair[1])), "binary digests")
            names = set() if mode == "original" else {"attention.h", "attention.inc", "gemm.h"}
            check(type(metal) is dict and set(metal) == names and all(map(is_sha, metal.values())),
                  "Metal source digests")
            flags(env, n)
            check(mode not in methods[:2] or env == CONTROL_FLAGS.get(mode, {}), "unexpected control flags")
            for role, sha in enumerate(pair):
                if sha is not None:
                    check(builds.setdefault((build, role), (sha, metal)) == (sha, metal),
                          "build changed across modes or lengths")
        by_length[n] = p
    return by_length


def targets(task, seed):
    rng = random.Random(seed)
    if task == "program":
        a, b = rng.sample(range(3, 19), 2)
        scale, delta = rng.randint(2, 6), rng.randint(1, 5)
        return [str(a * scale + delta + b * scale + delta)]
    routing = task == "routing"
    codes = rng.sample(range(100000, 1000000), 16 if routing else 8)
    if routing:
        codes = [codes[start + rng.randrange(2)] for start in range(0, 16, 2)]
    return [str(codes[i]) for i in rng.sample(range(8), 4 if routing else 8)]


def predictions(r, count):
    label, ids, answer = r["id"], r["token_ids"], r["answer"]
    check(type(ids) is list and len(ids) == count
          and all(type(x) is int and 0 <= x < 151936 for x in ids), label + " prediction IDs")
    check(type(answer) is str and answer.strip() == answer, label + " visible answer")
    stop = next((k for k, x in enumerate(ids) if x in (151643, 151645)), count)
    # Check decimal digits against Qwen's pre-stop IDs without a tokenizer.
    digits = "".join(str(x - 15) for x in ids[:stop] if 15 <= x <= 24)
    check(digits == re.sub("[^0-9]", "", answer), label + " visible digits")
    if all(15 <= x <= 24 or x == 220 for x in ids[:stop]):
        visible = "".join(" " if x == 220 else str(x - 15) for x in ids[:stop])
        check(visible.strip() == answer, label + " visible numbers")
    wanted = targets(r["task"], r["seed"])
    got = [answer] if len(wanted) == 1 else re.findall(r"(?<!\d)\d{6}(?!\d)", answer)
    fields(r, prediction_count=count, tokens_sha256=digest(ids), expected=wanted,
           exact_answer=answer.split() == wanted,
           correct_positions=sum(a == b for a, b in zip(got, wanted)))


def trace_peak(row, trace):
    label = row["id"]
    check(type(trace) is list and len(trace) == row["samples"], label + " process sample count")

    def resident(c):
        check(c[0] >= c[1], label + " compressed bytes")
        return c[0] - c[1] + c[2] + c[3]

    last_p = last_s = -1
    samples, late = [], []
    for point in trace:
        check(len(point) == len(COLUMNS) and all(type(v) is int and v >= 0 for v in point[2:]),
              label + " memory counters")
        p, s = point[:2]
        check(number(p) and number(s) and p >= 0 and s >= 0 and p > last_p and s > last_s,
              label + " sample clock")
        last_p, last_s = p, s
        total, mapped = point[2:7], point[7:]
        base, file_bytes = resident(total), resident(mapped)
        check(base >= file_bytes and total[4] >= mapped[4], label + " mapped counters")
        estimated = max(total[4], base + max(0, mapped[4] - file_bytes)) / 2**30
        samples.append(estimated)
        if s > row["ttft_s"] + 3:
            late.append(estimated)
    check(max(samples) == row["peak_gib"] and (median(late[-4:]) if late else None) == row["late_gib"],
          label + " peak or late memory")


def measurements(r, count):
    label = r["id"]
    for key in ("created_unix", "ttft_s", "first_text_s", "generation_seconds", "engine_seconds",
                "decode_tps", "peak_gib"):
        check(number(r[key]) and r[key] > 0, label + " " + key)
    check(r["ttft_s"] <= r["first_text_s"] <= r["engine_seconds"] < r["seconds"], label + " timing")
    generation = (count - 1) / r["decode_tps"]
    fields(r, generation_seconds=generation, engine_seconds=r["ttft_s"] + generation)
    check(type(r["samples"]) is int and r["samples"] >= 10 and r["peak_gib"] < 24,
          label + " peak or samples")
    late = r["late_gib"]
    check(late is None or (number(late) and 0 < late <= r["peak_gib"]), label + " late memory")
    life = r["lifetime_peak"]
    check(life is None or (type(life) is int and life > 0), label + " lifetime footprint")


def observation(row, plans):
    n, phase, mode = row["n"], row["phase"], row["mode"]
    check(type(n) is int and n in plans, "trial without plan")
    p = plans[n]
    check(mode in p["sha_by_mode"], "unregistered mode")
    if phase == "holdout":
        check(mode in p["methods"] and row["task"] in TASKS, "unregistered holdout")
        i = TASKS.index(row["task"])
        task, seed, count = TASKS[i], SEED + n + 193 * i, 256
    elif phase == "tune":
        i, task, seed, count = 0, "logbook", 902033 + n, 64
    else:
        check(phase == "audit", "invalid trial phase")
        i, task, seed, count = 0, "routing", 827401 + n, 64
    block = f"{phase}-{i:02}-{n}"
    label = block + "-" + mode
    check(row["id"] == label and type(row["ok"]) is bool, "bad trial ID or outcome")
    build, style, cap = spec(mode)
    env = p["env"][mode]
    fields(row, block=block, task=task, seed=seed, build=build, prefill=style,
           cache_mib=cap, env=env, decoder="standard")
    check(number(row["seconds"]) and row["seconds"] > 0, label + " duration")
    if not row["ok"]:
        check(type(row["error"]) is str and row["error"].strip()
              and not ({"token_ids", "ttft_s", "peak_gib"} | REF_FIELDS).intersection(row),
              label + " invalid failure")
        return n, phase, i

    audit = phase == "audit"
    sha = p["sha_by_mode"][mode][int(audit)]
    check(sha is not None and "error" not in row, label + " unregistered executable or error")
    # Per nonfinal layer, the paired gate/up removes one physical CPU product
    # per tail block. The 32K schedule has eleven other products per layer.
    paired = env.get("OS_FF_SPEED") == "pair"
    blocks = int(env.get("OS_FF_TAIL_BLOCKS", "3"))
    products = (4 if paired else 5) if n == 8192 else 11 + (2 if paired else 3) * blocks
    panels = int(build == "daypanel" and n == 8192)
    pages = (n + count + 1024 + 511) // 512
    fields(row, binary_sha256=sha, metal_sha256=p["metal"][mode], reused_tokens=0,
           swapouts_pages=0, mlx_revision=MLX, cache_allocated_bytes=pages * 512 * KV_BYTES,
           split_projections=0 if mode == "original" else 39 * (products + panels),
           overlapped_attention=0 if mode == "original" else (39 * (1 + panels) if n == 8192 else 156))
    if audit:
        fields(row, active_bytes=n * KV_BYTES)
        check(is_sha(row["cache_sha256"]), label + " active cache digest")
    else:
        check("active_bytes" not in row and "cache_sha256" not in row, label + " timing instrumented")
    check(is_sha(row["prompt_sha256"]), label + " prompt digest")
    if phase != "holdout":
        fields(row, prompt_sha256=PROMPTS[n, phase])
    pos = row["record_positions"]
    check(type(pos) is list and len(pos) == (1 if task == "program" else 8)
          and all(type(v) is int and 0 < v < n for v in pos)
          and pos == sorted(set(pos)), label + " record positions")
    predictions(row, count)
    measurements(row, count)
    return n, phase, i


def outcome(r, ref):
    if r is None:
        return {"status": "missing"}
    if not r["ok"]:
        return {"status": "failed"}
    info = dict(predictions=r["prediction_count"], exact=r["exact_answer"],
                correct=r["correct_positions"], requested=len(r["expected"]))
    if r["phase"] == "audit":
        info["active_bytes"] = r["active_bytes"]
    else:
        info.update(ttft_s=r["ttft_s"], peak_gib=r["peak_gib"], decode_tps=r["decode_tps"])
    attached = REF_FIELDS.intersection(r)
    if r is ref:
        check(not attached, r["id"] + " self reference")
        return dict(info, status="reference")
    if ref is None or not ref["ok"]:
        # A partial archive can lack the original. Do not trust cached savings.
        if attached:
            check(attached == REF_FIELDS and type(r["agrees"]) is bool
                  and r["ref_id"] == r["block"] + "-original"
                  and all(number(r[k]) and r[k] > 0 for k in ("ref_peak", "ref_ttft")),
                  r["id"] + " incomplete reference")
            fields(r, saving_pct=100 * (1 - r["ttft_s"] / r["ref_ttft"]))
        return dict(info, status="unpaired")
    matched = sum(a == b for a, b in zip(r["token_ids"], ref["token_ids"]))
    visible = all(r[k] == ref[k] for k in ("answer", "exact_answer", "correct_positions"))
    agrees = visible and matched == r["prediction_count"]
    saved = 100 * (1 - r["ttft_s"] / ref["ttft_s"])
    if r["phase"] == "audit":
        info["cache_match"] = r["cache_sha256"] == ref["cache_sha256"]
        agrees = agrees and info["cache_match"]
    else:
        info["saved_pct"] = saved
    if r["phase"] != "holdout":
        check(ref["created_unix"] < r["created_unix"], r["id"] + " reference ran too late")
    if ref["created_unix"] < r["created_unix"]:
        fields(r, agrees=agrees, ref_id=ref["id"], ref_peak=ref["peak_gib"],
               ref_ttft=ref["ttft_s"], saving_pct=saved)
    else:
        check(not attached, r["id"] + " premature comparison")
    return dict(info, status="match" if agrees else "mismatch", matched=matched, visible_match=visible)


def comparison(triples, methods):
    """Only complete, same-input triples enter these descriptive numbers."""
    if not triples:
        return None
    rows = {}
    for mode in methods:
        series = [t[mode] for t in triples]
        rows[mode] = dict(mean_ttft_s=mean(r["ttft_s"] for r in series),
                          mean_engine_s=mean(r["engine_seconds"] for r in series),
                          median_decode_tps=median(r["decode_tps"] for r in series),
                          max_peak_gib=max(r["peak_gib"] for r in series),
                          exact=sum(r["exact_answer"] for r in series),
                          correct=sum(r["correct_positions"] for r in series),
                          requested=sum(len(r["expected"]) for r in series))
    orig, prior, selected = (rows[m]["mean_ttft_s"] for m in methods)
    return dict(documents=len(triples), positions=256 * len(triples), metrics=rows,
                saved_pct=100 * (orig - selected) / orig, saved_s=orig - selected,
                saved_vs_incumbent_pct=100 * (prior - selected) / prior,
                saved_vs_incumbent_s=prior - selected,
                faster_than_incumbent=sum(t[methods[2]]["ttft_s"] < t[methods[1]]["ttft_s"]
                                          for t in triples),
                limit35_s=orig * .65, limit40_s=orig * .60,
                seconds_to_35=selected - orig * .65, seconds_to_40=selected - orig * .60)


def section(plan, groups):
    n = plan["n"]
    methods = plan["methods"]
    modes = methods + sorted(set(plan["sha_by_mode"]) - set(methods))
    required, preparatory, chronology, held, triples = [], [], [], [], []

    def inspect(group, names):
        items = {m: outcome(group.get(m), group.get("original")) for m in names}
        required.extend(items[m]["status"] for m in methods)
        return items

    screens = inspect(groups.get((n, "tune", 0), {}), modes)
    audits = inspect(groups.get((n, "audit", 0), {}), modes)
    for phase in ("tune", "audit"):
        stage = groups.get((n, phase, 0), {})
        preparatory.extend(r["created_unix"] for m, r in stage.items() if m in methods and r["ok"])
    for i, order in enumerate(ORDER):
        group = groups.get((n, "holdout", i), {})
        items = inspect(group, methods)
        observed = [methods[j] for j in order if j < len(methods) and group.get(methods[j], {}).get("ok")]
        chronology.extend(group[m]["created_unix"] for m in observed)
        held.append(dict(task=TASKS[i], order=observed, runs=items))
        if len(observed) == 3:
            triples.append(group)
    check(chronology == sorted(set(chronology)), f"{n} holdout order")
    if preparatory and chronology:
        check(max(preparatory) < min(chronology), f"{n} screen or audit after holdout")
    if "failed" in required or "mismatch" in required:
        status = "rejected"
    elif len(methods) < 3 or "missing" in required or "unpaired" in required:
        status = "partial"
    else:
        status = "verified"
    return dict(status=status, methods=methods, screens=screens, audits=audits, holdout=held,
                paired=comparison(triples, methods), gates=None)


def gates(section):
    candidate = section["methods"][2]
    stats = section["paired"]
    peak = stats["metrics"][candidate]["max_peak_gib"]
    wait = stats["metrics"][candidate]["mean_ttft_s"]
    under = peak < 12
    hit35, hit40 = wait <= stats["limit35_s"], wait <= stats["limit40_s"]
    return dict(under_12_gib=under, saved_35_pct=hit35, saved_40_pct=hit40,
                combined_35=under and hit35, combined_40=under and hit40,
                **(dict(saved_60_pct=stats["saved_pct"] >= 60,
                        combined_60=under and stats["saved_pct"] >= 60) if ARCH else {}))


def verify(plans, rows, memory=None, plans_sha256=None):
    by_length = manifest(plans)
    frozen = digest(plans)
    check(plans_sha256 is None or frozen == plans_sha256, "changed plan digest")
    check(type(rows) is list, "expected trial list")
    groups, successful, failed, prompts = {}, {}, [], {}
    for row in rows:
        key = observation(row, by_length)
        group = groups.setdefault(key, {})
        check(row["mode"] not in group, "duplicate trial")
        group[row["mode"]] = row
        if row["ok"]:
            successful[row["id"]] = row
            identity = row["prompt_sha256"], row["record_positions"]
            check(prompts.setdefault(key, identity) == identity, row["id"] + " unmatched input")
        else:
            failed.append(row["id"])
    check(len({ident[0] for ident in prompts.values()}) == len(prompts), "reused document")
    check(len({r["created_unix"] for r in successful.values()}) == len(successful),
          "duplicate measurement time")
    if memory is not None:
        check(memory["columns"] == COLUMNS and type(memory["traces"]) is dict, "memory layout")
        remaining = successful.copy()
        for name, trace in memory["traces"].items():
            label = name[3:] if name.startswith("ff/") else name
            check(label in remaining, "unexpected or duplicate memory trace")
            trace_peak(remaining.pop(label), trace)
        check(not remaining, "missing memory trace")
    lengths = {str(n): section(by_length[n], groups) if n in by_length
               else dict(status="partial", methods=[], gates=None) for n in INCUMBENT}
    states = {s["status"] for s in lengths.values()}
    status = "rejected" if "rejected" in states else ("partial" if "partial" in states else "verified")
    overall = None
    if status == "verified":
        for s in lengths.values():
            s["gates"] = gates(s)
        overall = {k: all(s["gates"][k] for s in lengths.values())
                   for k in (("combined_35","combined_40","combined_60") if ARCH else ("combined_35","combined_40"))}
    return dict(status=status, plans_sha256=frozen, completed=len(successful), failures=sorted(failed),
                memory_recomputed=memory is not None, process_samples=sum(r["samples"] for r in successful.values()),
                lengths=lengths, gates=overall)


def archive(folder, pinned=None):
    counters = folder / "memory.json"
    memory = None
    if counters.exists():
        memory = load(counters)
        check(type(memory) is dict, "invalid memory archive")
    return verify(load(folder / "plans.json"), load(folder / "trials.json"), memory, pinned)


def display(data):
    source = "recomputed from counters" if data["memory_recomputed"] else "recorded estimates"
    print(f'{data["status"].upper()}   {data["completed"]} completed   sampled peaks {source}')
    for label in data["failures"]:
        print("Failed trial excluded", label)
    for n, s in data["lengths"].items():
        count = s["paired"]["documents"] if s.get("paired") else 0
        print(f'{n}   {s["status"]}   {count}/4 complete holdout triples')
        if not s["methods"]:
            continue
        for name, r in s["screens"].items():
            timing = f'   {r["ttft_s"]:.3f} s   {r["peak_gib"]:.3f} GiB' if "ttft_s" in r else ""
            print(f'  {name}   screen {r["status"]}{timing}   audit {s["audits"][name]["status"]}')
        for item in s["holdout"]:
            print(" ", item["task"], " / ".join(r["status"] for r in item["runs"].values()))
        if count:
            stats = s["paired"]
            for name, r in stats["metrics"].items():
                print(f'  {name}   mean TTFT {r["mean_ttft_s"]:.3f} s   peak {r["max_peak_gib"]:.3f} GiB'
                      f'   median {r["median_decode_tps"]:.2f} tokens/s   exact {r["exact"]}/{count}')
            print(f'  Observed reduction vs original {stats["saved_pct"]:.3f}%'
                  f'   vs incumbent {stats["saved_vs_incumbent_pct"]:.3f}%')
    if data["gates"] is None:
        print("No performance decision until both lengths are verified.")
    else:
        for pct in ((35, 40, 60) if ARCH else (35, 40)):
            outcome = "met" if data["gates"][f"combined_{pct}"] else "missed"
            print(f"At least {pct}% lower mean TTFT and peak under 12 GiB at both lengths   {outcome}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--plans-sha256")
    args = parser.parse_args()
    try:
        result = archive(args.folder, args.plans_sha256)
    except Invalid as error:
        sys.exit("INVALID   " + str(error))
    except (OSError, ValueError, TypeError, LookupError, ArithmeticError, RecursionError) as error:
        sys.exit("INVALID   unreadable or malformed archive (" + type(error).__name__ + ")")
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
    if result["status"] == "rejected":
        sys.exit(1)
    if args.require_complete and result["status"] == "partial":
        sys.exit(2)


if __name__ == "__main__":
    main()
