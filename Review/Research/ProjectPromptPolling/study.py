"""8K only. Original finer schedule versus two additional same-shape prompt cuts."""
from hashlib import sha256
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "ProjectPathCheck"
for name, pin in {
    "boundaries.py": "d663063008629a997280d491186bd87cc7b973c275203f6c01fa6b67fdd45ab6",
    "sender_study.py": "8faf3413f1c24b88fafc4662a537143a577f87979b912149299d0b0b29149649",
}.items():
    path = CONTROL / name
    if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("changed reference driver")
B = runpy.run_path(str(CONTROL / "boundaries.py"))
S = runpy.run_path(str(HERE / "stage.py"))
Reference, L, check = (B[k] for k in ("Boundaries", "L", "check"))
check(S["BASE"] == Reference.source, "unbound schedule source")
ARMS = ("fine", "four")
MAXIMA = ("sampled_peak_bytes", "peak_mlx_bytes", "lifetime_rss_bytes", "lifetime_footprint_bytes")
FIRST = [41] + [code for i in range(39) for code in (81+i, 42+i, 120+i, i+1)]


def injected(fn, **kw):
    # Dedicated globals per verifier. Never edit the frozen validator or its input event.
    return FunctionType(fn.__code__, dict(fn.__globals__, **kw))


def validator(arm):
    check(arm in ARMS, "unknown first-chunk schedule")
    original = B["validator"]()
    if arm == "fine":
        return original
    bound = injected(original.__globals__["check_agent"], FIRST=FIRST)
    return injected(original, check_agent=bound)


def frame(event, marker, arm):
    """Unpack the extra samples. The reference verifier checks all remaining fields unchanged."""
    check(event["n"] == 8192 and event["mode"] == "deadline" and arm in ARMS,
          "unregistered request")
    payload = dict(marker)
    check(payload.pop("polling") == arm and payload["arm"] == "fine", "wrong polling choice")
    groups = payload.pop("samples")
    check(type(groups) is list and len(groups) == 2, "missing slot measurements")
    peak = 0
    maxima = {}
    for slot, (key, samples) in enumerate(zip(("agent_a", "agent_b"), groups, strict=True)):
        job = event[key]
        check(type(samples) is list, "bad measurement list")
        points = job["polls"]
        # The first chunk is 2,048 rows for A and 2,047 private rows for B.
        # No extra cut is valid after the first KV39 of either job.
        stops = [i for i, p in enumerate(points) if p["layer"] >= 42]
        check(len(stops) == len(samples), "missing or repeated live intermediate")
        for i, m in zip(stops, samples, strict=True):
            code, poll = points[i]["layer"], points[i]["at_ns"]
            check(type(m) is dict and set(m) == {"code", "tensor_bytes", "active_bytes",
                "cache_bytes", "peak_bytes", "at_ns", "start_ns", "before_bytes", "prior_peak_bytes"}
                and all(type(v) is int for v in m.values()),
                "bad live measurement shape")
            check(i > 0 and points[i-1]["at_ns"] < m["start_ns"] < m["at_ns"] <= poll and code == m["code"],
                  "sample outside charged interval")
            kind = "gate" if code < 81 else "x" if code < 120 else "up"
            logical = (2048-slot) * 2 * (5120 if kind == "x" else 17408)
            check(m["tensor_bytes"] == logical and logical <= m["active_bytes"] <= m["peak_bytes"]
                  and m["cache_bytes"] >= 0 and 0 < m["before_bytes"] <= m["prior_peak_bytes"]
                  and peak <= m["prior_peak_bytes"] <= m["peak_bytes"] <= event["peak_mlx_bytes"],
                  "impossible intermediate or allocator counters")
            peak = m["peak_bytes"]
            item = maxima.setdefault(key + "_" + kind, {"points": 0})
            item["points"] += 1
            for field in ("tensor_bytes", "active_bytes", "cache_bytes", "peak_bytes"):
                item[field] = max(item.get(field, 0), m[field])
            for field, value in (("eval_duration_ns", m["at_ns"] - m["start_ns"]),
                                 ("new_peak_bytes", peak - m["prior_peak_bytes"]),
                                 ("net_active_bytes", m["active_bytes"] - m["before_bytes"])):
                item[field] = max(item.get(field, value), value)
        if event["route"] == key:
            # Poll and receipt are serialized on the same lock. Equal timestamps on the
            # previous empty poll are ambiguous, so refuse to award an interruption.
            prior = points[-2]["at_ns"] if len(points) > 1 else job["opened_ns"]
            check(prior < event["received_ns"] <= points[-1]["at_ns"] == event["chat"]["begin_ns"],
                  "not the first eligible delivery")
    return payload, maxima


def compare(rows, ready):
    by = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    check(all(len(v) == 8 for v in by.values()), "unpaired screen")
    def total(arm, field):
        return sum(row[field] for row in by[arm])
    def saved(field):
        return total("fine", field) - total("four", field)
    pairs = []
    for base, new in zip(by["fine"], by["four"], strict=True):
        check(base["value"] == new["value"], "different deadlines")
        win = (new["extra_pickup"] and new["on_time_service"] and base["on_time_service"]
               and new["queue_ns"] < base["queue_ns"] and new["claim_ns"] < base["claim_ns"]
               and new["submit_ns"] < base["submit_ns"] and new["intended_ns"] < base["intended_ns"])
        delta = {k: base[k] - new[k] for k in
                 ("overshoot_ns", "queue_ns", "private_ns", "claim_ns", "submit_ns", "intended_ns")}
        check(delta["intended_ns"] == delta["claim_ns"] + delta["private_ns"] ==
              delta["overshoot_ns"] + delta["submit_ns"] ==
              delta["overshoot_ns"] + delta["queue_ns"] + delta["private_ns"], "unexplained gain")
        pairs.append(dict(deadline_ms=new["value"], new_claim=win, saved=delta))
    claims = sum(p["new_claim"] for p in pairs)
    wins = sum(p["saved"]["intended_ns"] > 0 for p in pairs)
    metrics = ("first_ns", "hit_ns", "finish_ns")
    progress = {k: [total(a, k) for a in ARMS] for k in metrics}
    completion = all(100 * new <= 103 * old for old, new in progress.values())
    latency = wins >= 5 and claims >= 2 and saved("intended_ns") >= 8 * 5_000_000 and all(
        saved(k) > 0 for k in ("queue_ns", "submit_ns", "claim_ns"))
    maxima = {arm: {k: max(row[k] for row in group) for k in MAXIMA} for arm, group in by.items()}
    changes = {k: maxima["four"][k] - maxima["fine"][k] for k in MAXIMA}
    rises = [k for k, change in changes.items() if change > 0]
    return dict(pairs=pairs, new_opportunity_wins=claims, scheduled_wins=wins,
                mean_scheduled_saved_ms=saved("intended_ns") / 8e6,
                progress_totals_ns_fine_four=progress, completion_guard=completion,
                latency_guard=latency, maxima_bytes=maxima, change_bytes=changes,
                memory_regressions=rises, advance=ready and latency and completion and not rises)


class Polling:
    name = "prompt-polling"
    repo = "missing-explicit-polling-source"
    source = S["SOURCE"]
    revision = Reference.revision
    marker = b"PROJECT_PROMPT_POLLING "
    profiles = ("screen",)
    purpose = ("8K warm depth two. Matched fine vs normalized input, gate, up, next KV. "
               "Two genuine new pickups winning on both clocks before and after service, 5/8 scheduled "
               "wins, >=5ms mean, shorter queues, <=3% A/B first and final delay. No rise in four maxima. "
               "Exact natural controls, active states, 2560 MiB KV and <12 GiB sampled. No release or p95.")

    @staticmethod
    def files():
        return dict(earlier=Reference.files(), base=S["BASE"], dependencies=S["DEPENDENCIES"],
                    files={k: L["digest"](L["read"](HERE, k)) for k in
                           ("stage.py", "Projections.swift.in", "study.py", "opportunities.py")})

    @staticmethod
    def schedule(n, profile):
        check(n == 8192 and profile == "screen", "8K only")
        jobs, arms = Reference.schedule(n, profile)
        return ([[call, label.replace("poll-", "polling-"), mode, t] for call, label, mode, t in jobs],
                ["fine" if a == "base" else "four" for a in arms])

    @staticmethod
    def options(arm):
        check(arm in ARMS, "unknown schedule")
        return dict(Reference.options("fine"), OS_PROJECT_PROMPT_POLLING=arm)

    @staticmethod
    def verify(ctx, p, event, marker, command, arm, ack):
        payload, maxima = frame(event, marker, arm)
        verify = injected(Reference.verify, validator=lambda: validator(arm))
        result = verify(ctx, p, event, payload, command, "fine", ack)
        ticket = event["chat"]
        private = ticket["visible_ns"] - ticket["begin_ns"]
        claim = ticket["begin_ns"] - event["due_ns"]
        check(claim == result["overshoot_ns"] + result["queue_ns"]
              and result["intended_ns"] == private + claim
              and result["submit_ns"] == private + result["queue_ns"], "clock inconsistency")
        code = result["claim_code"]
        result.update(extra_pickup=arm == "four" and code is not None and 81 <= code <= 158,
                      claim_ns=claim, private_ns=private, intermediate_maxima=maxima,
                      kv_required_bytes=max(event[k]["admission"]["required"]
                                            for k in ("agent_a", "agent_b", "chat")))
        return result

    @staticmethod
    def outcome(rows, p):
        jobs, arms = Polling.schedule(p["n"], p["profile"])
        check(0 < len(rows) <= len(jobs) and [r["command"] for r in rows] == jobs[:len(rows)]
              and [r["arm"] for r in rows] == arms[:len(rows)] and all(
                  (r["mode"], r["value"]) == ("deadline", int(r["command"][3])) for r in rows),
              "changed schedule")
        result = L["summary_common"](rows, p["n"], p["profile"])
        check(all(r["jobs"] == 3 and r["exact"] == 3 and r["tokens"] == 63 and r["warmup_ids"] == 7
                  and 0 < r["kv_required_bytes"] <= 2560 << 20 for r in rows), "natural controls or KV drift")
        stage = all(r["on_time_service"] for r in rows)
        ready = result["eligible"] and stage and all(0 < r["sampled_peak_bytes"] < 12 << 30 for r in rows)
        result.update(complete=len(rows) == len(jobs), all_in_stage=stage, advance=False,
                      paired_p95_established=False, operational_recommendation=False)
        if result["complete"]:
            result.update(compare(rows, ready))
        return result


if __name__ == "__main__":
    L["cli"](Polling)
