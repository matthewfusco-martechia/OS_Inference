"""Offline timing falsifier. Input is exactly the released p-poll-8192-01 package."""
from hashlib import sha256
import json
from pathlib import Path
import sys


INDEX = "66549527bd0027bb34946adbb083fc7283a5042e271c610c4f20f10449048c70"
PLAN = "b5e722bfc246e2e4132f8359fa7a7cda28c4fb67af30d770ba525563581b5f36"
SEAL = "60e3566c90c4cb1e3526396abd8612c2358c6b70696a5bd6226eb3c5275e0e02"
ARMS = ("fine", "four")
SEGMENTS = ("open", "a_chunk", "a_remaining_to_first", "a_after_first",
            "between", "b_chunk", "b_remaining_to_first", "b_after_first")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(path, pin):
    check(path.is_file() and not path.is_symlink(), "missing regular file")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "digest mismatch")
    return json.loads(raw)


def load(root):
    root = Path(root)
    data = root / "data"
    check(not root.is_symlink() and not data.is_symlink(), "aliased package")
    idx = pinned(root / "index.json", INDEX)
    check(idx["study"] == dict(pin=PLAN, evidence=SEAL, kind="prompt-polling", stopped=False),
          "wrong screen")
    plan = pinned(data / "plan.json", PLAN)
    seal = pinned(data / "registry.json", SEAL)
    names = ["%02d.json" % i for i in range(16)]
    check(set(seal["files"]) == set(names) and seal["pin"] == PLAN and
          idx["report_sha256"] == seal["report_sha256"] and
          idx["files"] == {**seal["files"], "plan.json": PLAN, "registry.json": SEAL,
                           "verified.json": seal["report_sha256"]}, "incomplete seal")
    report = pinned(data / "verified.json", seal["report_sha256"])
    check(report["pin"] == PLAN and report == pinned(root / "verified.json", idx["report_sha256"])
          and report["summary"] == pinned(root / "summary.json", idx["summary_sha256"]),
          "changed published report")
    rows = [pinned(data / name, seal["files"][name]) for name in names]
    return plan, report, rows


def opportunities(job, witness, samples, arm, slot, received=None):
    """Find where each synchronized optional evaluation sits relative to inbox receipt."""
    steps = [41]
    for i in range(39):
        steps.extend([81+i, 42+i, 120+i, 1+i] if arm == "four" else [42+i, 1+i])
    check(arm in ARMS and slot in (0,1), "unsupported route")
    picks = witness["stages"]
    check(picks and picks == steps[:len(picks)] and witness["captured"] == 39 and
          witness["start"] == (0,6144)[slot] and witness["end"] == (2048,8191)[slot] and
          witness["slot"] == slot and len(samples) == witness["evaluated"] ==
          sum(x >= 42 for x in picks), "noncanonical boundary")
    polls = job["polls"]
    check(all(p["at_ns"] < q["at_ns"] for p,q in zip(polls,polls[1:])) and
          [(p["rows"], p["layer"]) for p in polls] ==
          ([(2048, x) for x in picks] if not slot else
           [(8191, x) for x in steps] + [(8192, 40), (8192, 0)]), "lost downstream poll")
    if slot == 1:
        check(picks == steps and received is None and witness["pickup"] is None and
              polls[-3]["at_ns"] <= witness["completed_ns"] <= polls[-2]["at_ns"],
              "B has an unaccounted interruption")
    else:
        previous = polls[-2]["at_ns"] if len(polls) > 1 else job["opened_ns"]
        check(witness["pickup"] == picks[-1] and previous < received <= polls[-1]["at_ns"],
              "missed or ambiguous earlier poll")
    sample = iter(samples)
    extra = []
    for j, code in enumerate(picks):
        if code < 42:
            continue
        m = next(sample)
        prev, at = polls[j-1]["at_ns"], polls[j]["at_ns"]
        start = m["start_ns"]
        check(m["code"] == code and prev < start < m["at_ns"] <= at,
              "missing or crossed synchronized interval")
        if code >= 81:
            extra.append(dict(before_start=start-prev, exposure=at-prev,
                              arrival_after_start=None if slot or j+1 < len(picks) else received-start,
                              ended=m["at_ns"]-start))
    return extra


def inspect(row, run):
    (e,) = row["events"]
    m = row["marker"]
    a, b, t = (e[k] for k in ("agent_a", "agent_b", "chat"))
    check(row["arm"] == run["arm"] == m["polling"] and m["ring"] == "two" and
          e["route"] == "agent_a" and e["disposition"] == "served" and e["owner_denied"]
          and e["due_ns"] == e["opened_ns"] + e["value"] * 1_000_000 and
          run["on_time_service"] and run["exact"] == 3 and e["n"] == 8192,
          "wrong clock or service")
    for slot, job in enumerate((a,b,t)):
        final = e["final"][str(slot)]
        check(job["slot"] == slot and job["status"] == "served" and
              job["reused"] == (0,6144,0)[slot] and
              final == {k: job[k] for k in ("active_tokens","cache_sha256")} and
              job["admission"]["required"] == (495,630,405)[slot] << 20 and
              job["admission"]["limit"] == 2560 << 20, "state or budget changed")
    check(e["due_ns"] <= e["submit_ns"] <= e["received_ns"] == t["received_ns"] <=
          t["begin_ns"] == a["polls"][-1]["at_ns"] <= t["visible_ns"] <= t["end_ns"] <=
          t["return_ns"] <= a["resume_ns"] <= a["first_ns"] <= a["last_ns"] <=
          a["return_ns"] <= b["begin_ns"] and e["outcome_ns"] == t["end_ns"],
          "no completed ticket before B")
    a_bound, b_bound = m["boundaries"]
    a_samples, b_samples = m["samples"]
    active = opportunities(a, a_bound, a_samples, row["arm"], 0, e["received_ns"])
    later = opportunities(b, b_bound, b_samples, row["arm"], 1)
    times = [e["clock_ns"], a["begin_ns"], a_bound["completed_ns"], a["first_ns"],
             a["last_ns"], b["begin_ns"], b_bound["completed_ns"], b["first_ns"], b["last_ns"]]
    check(times == sorted(times), "unordered progress")
    parts = dict(zip(SEGMENTS, [v-u for u,v in zip(times,times[1:])], strict=True))
    values = dict(first_ns=a["first_ns"]-a["begin_ns"], hit_ns=b["first_ns"]-b["begin_ns"],
                  finish_ns=sum(parts.values()), queue_ns=t["begin_ns"]-e["submit_ns"],
                  overshoot_ns=e["submit_ns"]-e["due_ns"], private_ns=t["visible_ns"]-t["begin_ns"],
                  claim_ns=t["begin_ns"]-e["due_ns"], submit_ns=t["visible_ns"]-e["submit_ns"],
                  intended_ns=t["visible_ns"]-e["due_ns"],
                  lifetime_footprint_bytes=m["after"]["peak_footprint_bytes"],
                  lifetime_rss_bytes=m["after"]["peak_resident_bytes"],
                  peak_mlx_bytes=e["peak_mlx_bytes"], sampled_peak_bytes=row["trace"]["sampled_peak_bytes"])
    check(all(run[k] == v for k,v in values.items()), "timing or memory mismatch")
    return parts, active, later


def analyze(root):
    plan, report, rows = load(root)
    s, runs = report["summary"], report["runs"]
    groups = {arm: [] for arm in ARMS}
    intervals, after, arrivals = [], [], []
    for i,(row,run) in enumerate(zip(rows,runs,strict=True)):
        check(i == row["index"] and row["pin"] == PLAN and
              row["arm"] == plan["arms"][i] and run["command"] == plan["commands"][i],
              "changed order")
        parts, active, later = inspect(row, run)
        groups[row["arm"]].append((run,parts))
        intervals += active
        after += later
        arrivals += [x for x in active if x["arrival_after_start"] is not None]
    for arm,group in groups.items():
        check(len(group) == 8 and all(max(x[k] for x,_ in group)==v for k,v in
                                      s["maxima_bytes"][arm].items()), "wrong peak")
    deltas, savings = [], []
    for (base,x), (test,y), pair in zip(*groups.values(), s["pairs"], strict=True):
        check(base["value"] == test["value"] == pair["deadline_ms"] and
              all(base[k]-test[k] == v for k,v in pair["saved"].items()), "mismatched pair")
        deltas.append({k:y[k]-x[k] for k in SEGMENTS})
        savings.append(pair["saved"])
    progress = {k:[sum(x[k] for x,_ in g) for g in groups.values()]
                for k in ("first_ns","hit_ns","finish_ns")}
    check(progress == s["progress_totals_ns_fine_four"] and not s["advance"] and
          not s["completion_guard"] and s["latency_guard"] and
          set(s["memory_regressions"]) == {"lifetime_rss_bytes","lifetime_footprint_bytes"},
          "changed screen decision")
    delta = {k:sum(d[k] for d in deltas) for k in SEGMENTS}
    excess = {k:max(0,new-(103*old)//100) for k,(old,new) in progress.items()}
    check(excess["finish_ns"] > 0 and excess["hit_ns"] > 0 and
          s["change_bytes"] == {k:s["maxima_bytes"]["four"][k]-v
                                for k,v in s["maxima_bytes"]["fine"].items()},
          "wrong high water or progress")
    # Arithmetic sensitivity only. No hypothetical savings are credited.
    return dict(advance=False, p95_established=False, source=INDEX, pairs=len(deltas),
        mean_ms={arm:{k:sum(x[k] for x,_ in g)/8e6 for k in savings[0]}
                 for arm,g in groups.items()},
        mean_saved_ms={k:sum(d[k] for d in savings)/8e6 for k in savings[0]},
        peak_change_bytes=s["change_bytes"], progress_totals_ns=progress,
        progress_over_gate_ns=excess, total_segment_change_ns=delta,
        total_finish_change_ns=sum(delta.values()), largest_pair_change_ns=max(sum(d.values()) for d in deltas),
        required_beyond_b_first_delta_ns=excess["finish_ns"]-delta["b_chunk"]-delta["b_remaining_to_first"],
        a_extra=len(intervals), b_extra_after_return=len(after),
        a_precheck_window_ns=sum(x["before_start"] for x in intervals),
        a_exposure_ns=sum(x["exposure"] for x in intervals),
        extra_pickups=len(arrivals),
        pending_by_eval_entry=sum(x["arrival_after_start"] <= 0 for x in arrivals),
        inside_eval=sum(0 < x["arrival_after_start"] < x["ended"] for x in arrivals),
        receipt_offset_ns=sorted(x["arrival_after_start"] for x in arrivals),
        later_eligibility_proven=False)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: audit.py p-poll-8192-01")
    print(json.dumps(analyze(sys.argv[1]), indent=2, sort_keys=True))
