"""Correct work per elapsed minute on sealed, fully matched combined panels."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLANS = {
    (8192, "smoke"): "00413dc0cc4ed7deb2270a333a547b927ade98cdd8589f56d284423ec34aca58",
    (32704, "smoke"): "3965d14a19e323d69a19411d5b152c820e12cbfa34c0f12f0c04918c3031be38",
    (8192, "screen"): "d10e79eb1081fb2f3e656e944deaf64ff4a2002d1a0fd140c5d265d39d485559",
    (32704, "screen"): "5e65ecee1d6eefdb3c69107c5f3a86c4cbb1ccb4e86239a812f3fcb45351fcd1",
}
SMOKE = {
    8192: "c637d3765b8ee196ee8a838a1431ee1439499c410db15d327117e437f57f5516",
    32704: "1b664e8e77a9711f4393c59761f037bf63887ed9b365628a9af52cf5d3cf61c5",
}
PINS = {
    "ProjectCombinedCheck/study.py": "48b464c96063e429731c8d1158c402f9bd7f183ff5174d2d5a08300ffe00cb8d",
    "ProjectCombinedCheck/audit.py": "c6793134b02d48e3377b7e8ed0cf9290a2734d0d47c1ed10e648cea10f47376c",
    "ProjectCombinedCheck/design.py": "36709506a92478426dd73fd4d3c3e444f8e18fca4ef56cee67b39be9563fc9bd",
    "ProjectStopCheck/stop.py": "e52b1a9d0de6cc1e19d8bcff78389ee255665ea2a7fdcec05ae277009df7a9dd",
}
ROW, LIMIT, RESERVE = 46080, 2560 << 20, 2560 * 46080
MODES = ("00", "10", "01", "11")
STOPS = (151643, 151645)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def helpers():
    # Each invocation gets an isolated copy, including the score adapter below.
    for name, pin in PINS.items():
        p = HERE.parent / name
        require(p.resolve() == p and sha256(p.read_bytes()).hexdigest() == pin, "changed verifier")
    c = runpy.run_path(str(HERE.parent / "ProjectCombinedCheck/study.py"))
    old = c["P"]
    old["sources"](ROOT, old["DEPS"], old["LIB"])
    return c, runpy.run_path(str(ROOT / "scripts/project/report.py"))


def load(data, pin, stamp, c):
    """Authenticate the registry and complete inventory before reading any command."""
    folder = Path(data).absolute()
    require(folder.resolve() == folder and pin in PLANS.values() and c["H"]["receipt"](stamp),
            "unrecognized path, plan or seal")
    def get(name, expected):
        raw = c["read"](folder, name, expected)
        value = json.loads(raw)
        require(c["encode"](value) == raw, "noncanonical " + name)
        return value
    reg = get("registry.json", stamp)
    plan = get("plan.json", pin)
    n, profile = plan["n"], plan["profile"]
    require(PLANS[n, profile] == pin and (profile != "smoke" or stamp == SMOKE[n])
            and plan["limit"] == LIMIT and plan["reserve"] == RESERVE and c["D"]["ROW"] == ROW
            and plan["commands"] == c["D"]["commands"](n, profile), "wrong experiment")
    names = [f"{i:02}.json" for i in range(len(plan["commands"]))]
    require(reg["schema"] == 1 and reg["pin"] == pin and set(reg["files"]) == set(names)
            and set(reg) == {"schema", "pin", "files", "report_sha256"}
            and {p.name for p in folder.iterdir()} == set(names) | {"plan.json", "registry.json", "verified.json"}
            and all(c["H"]["receipt"](h) for h in [reg["report_sha256"], *reg["files"].values()]),
            "incomplete or unexpected evidence")
    verified = get("verified.json", reg["report_sha256"])
    require(verified["complete"] is True and verified["verified"] == len(names)
            and verified["pin"] == pin and len(verified["runs"]) == len(names), "partial report")
    return plan, [get(name, reg["files"][name]) for name in names], verified


def recheck(c, classic, plan, rows, verified):
    """Reuse the original audit with signed-off scores and fixture metadata as inputs."""
    n = plan["n"]
    require(c["digest"](c["encode"](plan)) == verified["pin"] == PLANS[n, plan["profile"]]
            and len(rows) == len(plan["commands"]), "wrong plan or missing commands")
    manifest = json.loads(c["read"](ROOT, "docs/prefill/project-verification/manifest.json", c["S"]["MANIFEST"]))
    cases = {v["name"]: v for v in manifest["cases"] if v["size"] == n}
    cases["chat_long"] = dict(cases["chat_short"], name="chat_long", length=1024, sha256=plan["long_private"])
    controls = {}
    for cmd, run in zip(plan["commands"], verified["runs"], strict=True):
        if cmd[5] == "alone" and cmd[2] == "forced":
            name = cmd[6]
            controls[name] = run["tasks"][name]["score"]

    def answer(ctx, case, ids, forced):
        score = controls[case["name"]]
        require(type(ids) is list and 1 <= len(ids) <= 64 and
                all(type(t) is int and 0 <= t < 151936 for t in ids), "bad predictions")
        prefix = c["S"]["stopped"](ids)
        stopped = prefix[-1] in c["S"]["STOPS"]
        require((len(ids) == 64 if forced else ids == prefix and (stopped or len(ids) == 64))
                and score["stopped"] is stopped and not score["foreign_anywhere"] and not score["foreign_visible"]
                and type(score["exact"]) is bool and (not score["exact"] or
                (score["visible"] and all(score["correct"].values()))), "invalid answer or stop")
        # Independently check the strict score on plain decimal replies. The sealed
        # scorer owns all text decoding, including post-stop and other token forms.
        words = prefix[:-1] if stopped else prefix
        if all(15 <= v <= 24 or v in (198, 220) for v in words):
            text = "".join(str(v-15) if v <= 24 else " " for v in words)
            require(score["exact"] == (text.split() == case["expected"]), "incorrect decimal score")
        return score

    c["D"]["inputs"] = lambda ctx, length: cases
    c["S"]["answer"] = answer
    # No tokenization here. A late visibility claim would require primary text replay.
    require(all(e["visible_ns"] is None or e["visible_ns"] <= e["last_ns"]
                for r in rows for e in r["events"]), "requires late-text verification")
    report = c["analyze"](({"classic": classic}, None), plan, verified["pin"], rows)
    require(c["encode"](report) == c["encode"](verified), "duration, score or resource drift")


def panels(commands, profile):
    """Select complete matched quadruples by frozen position, never by outcome."""
    require(len(commands) == {"smoke":14, "screen":42}.get(profile), "wrong schedule size")
    indices = range(9, 13) if profile == "smoke" else range(10, 42)
    groups = {}
    for i in indices:
        _, _, policy, share, priority, trigger, a, b, chat = commands[i]
        key, mode = ".".join((b, chat, trigger)), share + priority
        group = groups.setdefault(key, {})
        require(policy == "natural" and a == "agent_a" and trigger not in ("contract", "alone")
                and mode in MODES and mode not in group, "duplicate or ineligible arm")
        group[mode] = i
    require(all(set(g) == set(MODES) for g in groups.values()), "incomplete arm")
    return groups


def workload_design(plan, groups):
    """Use the pinned natural A stream, also required in every loaded queue."""
    ids = plan["original_controls"]["natural-agent_a"]["ids"]
    require(ids[-1] in STOPS and not any(t in STOPS for t in ids[:-1]), "A stop")
    result = {}
    for key, indices in groups.items():
        order = sorted(indices, key=indices.get)
        trigger = plan["commands"][indices[order[0]]][5]
        phase, number = trigger.split("-")
        require(phase in ("read", "decode") and int(number) > 0, "unknown trigger")
        remaining, boundary = None, "before_first_id"
        if phase == "decode":
            remaining = len(ids) - 1 - int(number)
            require(remaining >= 0, "trigger after stop")
            boundary = "terminal_boundary" if remaining == 0 else "during_answer"
        result[key] = dict(phase=phase, trigger=trigger, switch_order=order,
                           arrival_boundary=boundary, agent_a_stop_ordinal=len(ids),
                           agent_a_prestop_ids_remaining=remaining)
    return result


class Delivery(NamedTuple):
    exact: bool
    stopped: bool
    latency_ns: int
    last_latency_ns: int
    occupancy_ns: int

    @property
    def correct(self):
        return self.exact and self.stopped


def delivery(event, score, occupancy):
    """Classify a natural call after primary audit. Use the observed final callback."""
    ids, times = event["ids"], event["token_times_ns"]
    require(not event["forced"] and len(times) == len(ids) and 1 <= len(ids) <= 64
            and not any(t in STOPS for t in ids[:-1]), "natural predictions")
    stopped = ids[-1] in STOPS
    require((stopped or len(ids) == 64) and score["stopped"] is stopped
            and type(score["exact"]) is bool, "stop score drift")
    arrival, end = event["arrival_ns"], event["end_ns"]
    require(event["clock_ns"] <= arrival <= event["start_ns"] <= event["begin_ns"]
            < event["first_ns"] == times[0] <= times[-1] == event["last_ns"] <= end <= event["done_ns"]
            and occupancy > 0, "invalid delivery clocks")
    if score["exact"] and stopped:
        require(len(ids) > 1 and type(event["visible_ns"]) is int
                and times[0] <= event["visible_ns"] <= times[-1], "missing visible reply")
    return Delivery(score["exact"], stopped, end - arrival, times[-1] - arrival, occupancy)


def rates(entries, service, process):
    # Primary exactness is unchanged. Secondary success requires a real stop too.
    successes = [x for x in entries if x.correct]
    k = len(successes)
    return dict(attempted=len(entries), correct=k, failed=len(entries)-k,
                primary_exact=sum(x.exact for x in entries),
                wrong=sum(x.stopped and not x.exact for x in entries),
                truncated=sum(not x.stopped for x in entries),
                capped_exact=sum(x.exact and not x.stopped for x in entries),
                failed_service_ns=sum(x.occupancy_ns for x in entries if not x.correct),
                mean_correct_latency_ns=sum(x.latency_ns for x in successes)/k if k else None,
                mean_correct_stop_latency_ns=sum(x.last_latency_ns for x in successes)/k if k else None,
                correct_per_service_min=60_000_000_000*k/service,
                correct_per_process_min=60_000_000_000*k/process,
                service_ns_per_correct=service/k if k else None,
                process_ns_per_correct=process/k if k else None)


def aggregate(indices, rows, runs):
    require(indices and len(set(indices)) == len(indices)
            and len({runs[i]["switches"] for i in indices}) == 1, "duplicate or mixed switches")
    agents, chats, triples = [], [], []
    service = process = callbacks = gaps = denied = max_denied = 0
    memory = {}
    for i in indices:
        r, info = rows[i], runs[i]
        a, b, t = r["events"]
        require(info["loaded"] and not info["contract"] and not info["forced"]
                and info["count"] == 3, "control included")
        clock, done = a["clock_ns"], max(e["end_ns"] for e in (a, b, t))
        finish = max(e["last_ns"] for e in (a, b, t))
        require(all(e["clock_ns"] == clock and e["done_ns"] == done for e in (a, b, t))
                and finish - clock == info["finish_ns"] and done <= r["elapsed_ns"], "queue endpoints")
        if a["priority"]:
            require(a["begin_ns"] <= t["start_ns"] < t["end_ns"] <= a["resume_ns"] <= a["last_ns"],
                    "ticket outside interrupted call")
        else:
            require(b["end_ns"] <= t["start_ns"], "ticket before FIFO turn")
        cost = 0
        for e in (a, b, t):
            own = e["end_ns"] - e["start_ns"]
            if e is a and a["priority"]:
                own -= t["end_ns"] - t["start_ns"]
            job = delivery(e, info["tasks"][e["case"]]["score"], own)
            (chats if e is t else agents).append(job)
            cost += own
        span = done - clock
        queue = [*agents[-2:], chats[-1]]
        require(cost <= span == info["done_ns"] <= r["elapsed_ns"] and
                sum(job.exact for job in queue) == info["exact"], "queue totals")
        triples.append(Delivery(info["exact"] == 3, all(job.stopped for job in queue), span, finish - clock, span))
        service += span
        process += r["elapsed_ns"]
        callbacks += info["finish_ns"]
        gaps += span - cost
        d = a["deferral"]
        if d:
            denied += d["end_ns"] - d["start_ns"]
            max_denied = max(max_denied, d["admission"]["required"])
        for field in ("required", "retained", "sampled_peak_bytes", "peak_mlx_bytes"):
            memory[field] = max(memory.get(field, 0), info[field])
    return dict(indices=indices, service_ns=service, process_ns=process, last_callback_ns=callbacks,
                between_calls_ns=gaps, deferrals=sum(runs[i]["deferred"] for i in indices),
                rejected_attempt_ns=denied, max_rejected_kv_bytes=max_denied or None,
                max_required_kv_bytes=memory["required"],
                max_retained_kv_bytes=memory["retained"], sampled_peak_bytes=memory["sampled_peak_bytes"],
                peak_mlx_bytes=memory["peak_mlx_bytes"], missed_polls=sum(runs[i]["missed_polls"] for i in indices),
                jobs=rates(agents + chats, service, process), agents=rates(agents, service, process),
                agent_a=rates(agents[::2], service, process), second_agent=rates(agents[1::2], service, process),
                chat=rates(chats, service, process), all_three=rates(triples, service, process))


def review(data, pin, stamp):
    c, classic = helpers()
    plan, rows, verified = load(data, pin, stamp, c)
    recheck(c, classic, plan, rows, verified)
    groups = panels(plan["commands"], plan["profile"])
    design = workload_design(plan, groups)
    def tally(subset):
        return {mode: aggregate([g[mode] for g in subset], rows, verified["runs"]) for mode in MODES}
    result = dict(n=plan["n"], profile=plan["profile"], pin=pin, stamp=stamp, p95_established=False,
                  workload_design=design, phase_order_confounded=plan["profile"]=="screen",
                  limit_bytes=LIMIT, reserve_bytes=RESERVE, panels=groups,
                  excluded=sorted(set(range(len(rows))) - {v for g in groups.values() for v in g.values()}),
                  arms=tally(groups.values()))
    if len(groups) > 1:
        result["by_workload"] = {key:tally([g]) for key, g in groups.items()}
    return result


def smoke(n):
    folder = ROOT / f"docs/prefill/project-cycle2/evidence/c-smoke-{n}-01/data"
    return review(folder, PLANS[n, "smoke"], SMOKE[n])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sealed", nargs=3, metavar=("DATA", "PLAN_SHA256", "REGISTRY_SHA256"))
    args = parser.parse_args()
    output = review(*args.sealed) if args.sealed else [smoke(n) for n in SMOKE]
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
