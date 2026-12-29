"""Read-only 32K audit. Replay both original panels before any sensitivity calculation."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

BASE = Path(__file__).resolve().parents[2] / "Review"
EVIDENCE = BASE / "docs/prefill/project-cycle2/evidence"
VPLAN = "c53d0770315cd1812c1ec44a9ef3857fa844cea89474cb33213f37b1762d1d2b"
VSTAMP = "301e44c239ac0e0bf8b711a9ebecbfb958d1fcdf785dcb4b56082c9d2173e0bd"
GOAL = 20_000_000
PEAKS = ("sampled_peak_bytes", "peak_mlx_bytes", "lifetime_rss_bytes", "lifetime_footprint_bytes")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(name, digest):
    source = BASE / name
    require(source.resolve() == source and sha256(source.read_bytes()).hexdigest() == digest,
            "review source changed")
    return runpy.run_path(str(source))


def crossover(idle, busy, queues):
    """Largest uniform upper bound on queue, holding all other per-row time fixed."""
    require(len(idle) == len(busy) == len(queues) == 100 and
            all(type(x) is int and x > 0 for col in (idle, busy) for x in col) and
            all(type(q) is int and 0 <= q < t for q, t in zip(queues, busy)), "invalid clocks")
    idle95, busy95 = sorted(idle)[94], sorted(busy)[94]
    target = idle95 * 11 // 10

    def waits(cap):
        return sorted(t - q + min(q, cap) for q, t in zip(queues, busy))

    zero, test = waits(0), waits(GOAL)
    possible = zero[94] <= target
    limit = None
    if possible and busy95 > target:
        # The 95th wait is monotone in cap. An existing shorter queue stays shorter.
        lo, hi = 0, max(queues)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if waits(mid)[94] <= target:
                lo = mid
            else:
                hi = mid
        require(waits(lo)[94] <= target < waits(lo + 1)[94], "invalid crossing")
        limit = lo
    return dict(idle_p95_ns=idle95, busy_p95_ns=busy95, target_ns=target,
                observed_over=sum(t > target for t in busy), finite_cap_ns=limit,
                possible_with_zero_queue=possible, over_with_zero_queue=sum(t > target for t in zero),
                at_20ms_over=sum(t > target for t in test), at_20ms_p95_ns=test[94],
                at_20ms_slack_ns=target - test[94])


def warm():
    lib = pinned("Research/ProjectWarmQueueAudit/audit.py",
                 "b13e8945e1215d7f3ad3f0dedc3cc1b9a9707d95641026c7aba598d23476e110")
    panel, _, report, items, _ = lib["replay"](
        lib["SCREEN"], EVIDENCE / "w-generation-32704-01/data")
    require(len(panel["pairs"]) == 100 and not report["summary"]["target_met"], "changed warm panel")
    return lib["PINS"], report, items


def veto():
    lib = pinned("Research/ProjectPathCheck/veto.py",
                 "1d3bc2baab79bc8a58af58a6def43f2ba41c6bced3e07d39dd0e3f9a43889848")
    reg = pinned("scripts/project/registration.py",
                 "e09097d6a27af97a0d775d0d2e27ab06fe36458e798ee0970708f0b0455516e5")
    folder = EVIDENCE / "v-screen-32704-01/data"
    policy, read = lib["Veto"], lib["read"]

    class Sealed(lib["L"]["Study"]):
        # Bind to the published registration in lieu of rebuilding tokenizer inputs.
        def load(self, root, pin):
            require(root == folder and pin == VPLAN, "wrong veto plan")
            plan = self.parse(read(root, "plan.json", VPLAN))
            identity = reg["registration"](plan["binary"])
            require(plan["n"] == 32704 and plan["profile"] == "screen" and
                    plan["revision"] == policy.revision and plan["sources"] == policy.source and
                    plan["additional"] == policy.files() and plan["driver"] == lib["DRIVER"] and
                    plan["inputs"] == identity["inputs_sha256"] and
                    plan["checkpoint"] == identity["checkpoint_sha256"] and
                    (plan["commands"], plan["arms"]) == policy.schedule(32704, "screen"),
                    "veto registration mismatch")
            return plan

    study = Sealed((reg,), policy)
    report = study.replay(folder, VSTAMP)
    files = study.parse(read(folder, "registry.json", VSTAMP))["files"]
    require(not report["summary"]["advance"] and len(files) == 16, "changed veto outcome")
    return report, [study.parse(read(folder, k, files[k])) for k in (f"{i:02}.json" for i in range(16))]


def clocks(row, raw):
    e, = raw["events"]
    idle = row["mode"] == "alone"
    submit, chat = e["submit_ns"], e["chat"]
    start = submit if idle else e["signal_ns"]
    require(e["due_ns"] is None and start <= submit <= e["received_ns"] <= chat["begin_ns"] and
            row["intended_ns"] == chat["visible_ns"] - start and
            row["submit_ns"] == chat["visible_ns"] - submit and
            row["queue_ns"] == chat["begin_ns"] - submit and
            row["overshoot_ns"] == submit - start and
            (idle or (e["route"] == "agent_a" and e["disposition"] == "served"
                      and row["native_resumed"] and row["task_exact"] ==
                      {"agent_a": False, "agent_b": True, "chat": True})),
            "wrong clocks or lost failures")


def location(row, raw, estimate):
    """Every tied maximum counts. Sample time records end of sweep, not its start."""
    e, = raw["events"]
    b = e["agent_b"]
    require(e["reply_ns"] < b["begin_ns"] and e["chat"]["return_ns"] < b["begin_ns"]
            and b["admission"]["required"] == 1_793_064_960, "unmatched receiver")
    samples = [estimate(x) for x in raw["trace"]["samples"]]
    peak = max(x["estimated_resident_bytes"] for x in samples)
    require(peak == row["sampled_peak_bytes"], "sample disagreement")
    times = [round(x["seconds"] * 1e6) * 1000 for x in samples if x["estimated_resident_bytes"] == peak]
    layers = []
    for t in times:
        if t - 500 <= b["begin_ns"] or t + 500 >= b["first_callback_ns"]:
            return None
        if any(abs(p["at_ns"] - t) <= 500 for p in b["polls"]):
            return None
        layers.append(max((p["layer"] for p in b["polls"] if p["at_ns"] < t), default=0))
    return min(layers), max(layers)


def pressure(report, items, estimate):
    rows = report["runs"]
    points, count, late, unused = [], 0, 0, 0
    for i, (r, raw) in enumerate(zip(rows, items, strict=True)):
        require(raw["index"] == i, "launch order")
        clocks(r, raw)
        if r["mode"] == "alone":
            require(not raw["marker"]["decoders"], "idle ran an agent")
            continue
        count += 1
        loc = location(r, raw, estimate)
        if loc is not None:
            late += 1
            points.extend(loc)
        if r["arm"] == "recheck":
            b = raw["events"][0]["agent_b"]
            a_log, b_log = raw["marker"]["decoders"]
            require(a_log["slot"] == 0 and b_log["slot"] == 1, "reversed agents")
            for step in b_log["veto"]["steps"]:
                require(b["first_callback_ns"] <= step["attempt_ns"] and
                        "discarded_ns" not in step, "unexpected B veto")
                unused += int(step["rechecked"])
    return dict(loaded=count, all_peak_endpoints_in_b_prompt=late,
                preceding_poll_range=[min(points), max(points)] if points else None,
                b_rechecks_after_a_service=unused,
                peak_mlx_bytes=sorted({r["peak_mlx_bytes"] for r in rows if r["mode"] == "decode"}))


def contrast(report, items):
    result = {}
    for mode in ("alone", "decode"):
        rows = [(r, item) for r, item in zip(report["runs"], items, strict=True) if r["mode"] == mode]
        by = {arm: [(r, item) for r, item in rows if r["arm"] == arm] for arm in ("old", "recheck")}
        require(all(len(g) == 4 for g in by.values()), "unbalanced veto arms")
        delta = {k: max(r[k] for r, _ in by["recheck"]) - max(r[k] for r, _ in by["old"]) for k in PEAKS}
        # Startup differences are diagnostic only. Never normalize the registered high water.
        initial = {k: max(x["marker"]["before"][k] for _, x in by["recheck"]) -
                      max(x["marker"]["before"][k] for _, x in by["old"])
                   for k in ("peak_resident_bytes", "peak_footprint_bytes")}
        result[mode] = dict(peak_delta_bytes=delta, before_delta_bytes=initial)
    require([[mode, k] for mode, x in result.items() for k, d in x["peak_delta_bytes"].items() if d > 0]
            == report["summary"]["memory_regressions"], "changed memory verdict")
    return result


def windows(report, items):
    # Use actual receipts even in old, where the original score grants no veto win.
    slack, queues = [], {"old": [], "recheck": []}
    for r, raw in zip(report["runs"], items, strict=True):
        if r["mode"] != "decode":
            continue
        e, = raw["events"]
        step, = [s for s in raw["marker"]["decoders"][0]["veto"]["steps"]
                 if not s["resumed"] and s["ordinal"] == r["value"]]
        arrival = e["received_ns"]
        require(e["signal_ns"] <= step["attempt_ns"] < arrival < step["encoded_ns"]
                and ("discarded_ns" in step) == (r["arm"] == "recheck"), "not inside encode")
        slack.append(step["encoded_ns"] - arrival)
        queues[r["arm"]].append(r["queue_ns"])
    return dict(in_encode=len(slack), receipt_to_encoded_range_ns=[min(slack), max(slack)],
                queues_ns=queues)


def loaded_peak_pair(report, items, estimate):
    """Decompose the registered maxima, never substitute a phase-adjusted score."""
    maxima = []
    for arm in ("old", "recheck"):
        group = [(r, item) for r, item in zip(report["runs"], items, strict=True)
                 if r["mode"] == "decode" and r["arm"] == arm]
        top = max(r["sampled_peak_bytes"] for r, _ in group)
        (row, raw), = [(r, x) for r, x in group if r["sampled_peak_bytes"] == top]
        shot, = [s for s in raw["trace"]["samples"] if estimate(s)["estimated_resident_bytes"] == top]
        layer, last = location(row, raw, estimate)
        b = raw["events"][0]["agent_b"]["admission"]
        require(layer == last and b["tail"] == 2560 * 46080, "receiver pitch")
        maxima.append(dict(index=raw["index"], after_poll=layer, estimate=top,
                           dirty=shot["rows"]["TOTAL"]["dirty_bytes"],
                           footprint=row["lifetime_footprint_bytes"]))
    a, b = maxima
    delta = b["estimate"] - a["estimate"]
    footprint = b["footprint"] - a["footprint"]
    pitch = 2560 * 46080 // 40
    return dict(old=a, recheck=b, sampled_delta_bytes=delta, dirty_delta_bytes=b["dirty"] - a["dirty"],
                footprint_delta_bytes=footprint, one_layer_bytes=pitch,
                coincidence_residual_bytes=delta - footprint - (b["after_poll"] - a["after_poll"]) * pitch)


def audit():
    estimate = pinned("scripts/resident_memory.py",
                      "a6774886d647e15e930ff9ed9b3c97272a9bac0419922733ff3bcc29a102a382")["estimate"]
    pins, w, wr = warm()
    v, vr = veto()
    wp, vp = pressure(w, wr, estimate), pressure(v, vr, estimate)
    idle = [r for r in w["runs"] if r["mode"] == "alone"]
    busy = [r for r in w["runs"] if r["mode"] == "decode"]
    queues = [r["queue_ns"] for r in busy]
    tests = {k: crossover([r[k] for r in idle], [r[k] for r in busy], queues)
             for k in ("intended_ns", "submit_ns")}
    return dict(schema=1, warm_pins=pins, veto_plan=VPLAN, veto_stamp=VSTAMP,
                observed_min_queue_ns=min(queues), sensitivity_only=tests, warm=wp, veto=vp,
                veto_windows=windows(v, vr), recheck_minus_old=contrast(v, vr),
                loaded_peak_pair=loaded_peak_pair(v, vr, estimate),
                a_wrong_loaded=wp["loaded"] + vp["loaded"],
                historical_target_met=w["summary"]["target_met"], veto_advanced=v["summary"]["advance"],
                candidate_measured=False, release=False)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
