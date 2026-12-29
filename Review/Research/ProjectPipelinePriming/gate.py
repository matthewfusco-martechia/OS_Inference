"""Offline prerequisite and accounting tests. No launch, child, compile or model API."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"ProjectFollowUpCompile"
PINS = {"stage.py":"9cc8caa656df3524ba98ab52e6470afb187aad33dd2849797d03c150bb91a445",
        "Trace.h":"499aaa161334fbbefff6d88037ba96842b2379ab0d2f6681670705f74e83f182",
        "follow.py":"598bff4ccc22b4be1cfc8774cbca53a26f3abfb57825532614d00b2dae0fc1db"}
for name, pin in PINS.items():
    p = PREVIOUS/name
    if p.resolve() != p or sha256(p.read_bytes()).hexdigest() != pin:
        raise ValueError("parent source changed")
P = SimpleNamespace(**runpy.run_path(str(PREVIOUS/"follow.py")))
check = P.check
GAP = P.META["missing_gate_ns"]
ORDER = (False, True, True, False)
FAMILIES = (1, 2, 3)


def exposure(row, families, enabled=False):
    """Exclude concurrent setup, source assembly, GPU time and work after first submit."""
    obs = P.inspect(row)
    tr = row["trace"]
    if obs is None or obs["incomplete_gpu"] or not obs["expected_families"]:
        return None
    calls = tr["calls"]
    req = tr["requests"]
    submits = [v[2] for v in tr["commands"] if v[0] == 1 and v[1] > 0]
    if not submits or not obs["gpu_observed_union_ns"] or any(v[1] == 4 for v in calls):
        return None
    phase = row["result"]["warm"]["phase"]["elapsed_ns"]
    lo, hi = phase["graph"], min(min(submits), phase["predicted"])
    if not any(v[1] > 0 and v[3] < phase["predicted"] and v[4] > lo for v in tr["commands"]):
        return None
    # No prior use. A single new compiled key per selected family is the hypothesis.
    for f in families:
        if req[0][f] != int(enabled) or req[1][f] or req[2][f] <= 0:
            return None
        tags = sorted((t, op) for t, op, fam, _, _ in calls if fam == f and op < 4)
        target = 0 if enabled else 2
        if tags != [(target, 1), (target, 2), (target, 3)]:
            return None
    if lo >= hi:
        return None
    if enabled:
        return 0
    blockers = [(a, b) for t, op, fam, a, b in calls if t == 2 and op < 4 and fam not in families]
    blockers.extend((v[3], v[4]) for v in tr["commands"] if v[3] < v[4])
    direct = [(a, b) for t, op, fam, a, b in calls if t == 2 and fam in families and op in (2, 3)]
    builders = [(fam, a, b) for t, op, fam, a, b in calls if t == 2 and op == 1]
    for t, op, _, a, b in calls:
        if t == 2 and op == 5:
            owners = [f for f, x, y in builders if x <= a <= b <= y]
            if len(owners) == 1 and owners[0] in families:
                direct.append((a, b))
    return P.union_ns(blockers + direct, lo, hi) - P.union_ns(blockers, lo, hi)


def prerequisite(folder, pin, evidence):
    """Always replay the complete sealed parent. Never accept a detached summary."""
    folder = Path(folder)
    verified = P.replay(folder, pin, evidence)
    raw = (folder/"rows.jsonl").read_bytes()
    check(P.T.sha(raw) == evidence, "changed after replay")
    first, _, last = map(json.loads, raw.splitlines())
    summary = dict(parent_pin=pin, parent_evidence=evidence, parent_binary=first["binary"],
                   parent_crossed=verified["threshold_crossed"],
                   aligned_shortfall_ns=GAP, first_visible_ns=verified["first"]["visible_ns"],
                   last_visible_ns=verified["last"]["visible_ns"],
                   middle_stock_visible_ns=round(verified["observations"][1]["visible_ms"]*1e6),
                   selected=[], eligible_for_design=False, promotion=False, launch=False,
                   fallback="unchanged_stock", reason="parent_unresolved")
    if verified["threshold_crossed"] is not True:
        return summary
    def signature(row):
        t = row["trace"]
        return dict(requests=t["requests"][1:], dispatches=sum(c[1] for c in t["commands"]))
    if signature(first) != signature(last):
        return dict(summary, reason="parent_request_or_command_drift")
    lead = lambda r: min(c[2] for c in r["trace"]["commands"] if c[1]) - r["result"]["warm"]["phase"]["elapsed_ns"]["graph"]
    if not all(any(c[1] for c in r["trace"]["commands"]) for r in (first, last)):
        return dict(summary, reason="missing_dispatch")
    summary["pre_submit_delta_ns"] = lead(first)-lead(last)
    if summary["pre_submit_delta_ns"] < GAP:
        return dict(summary, reason="insufficient_pre_submit_change")
    summary["reason"] = "insufficient_attributable_first_use"
    options = []
    for count in range(1, 4):
        for fields in combinations(FAMILIES, count):
            a, b = (exposure(r, fields) for r in (first, last))
            if a is None or b is None:
                continue
            if any(first["trace"]["requests"][2][i] != last["trace"]["requests"][2][i] for i in fields):
                continue
            options.append(dict(selected=list(fields), first_direct_ns=a, last_direct_ns=b,
                                direct_delta_ns=a-b))
    summary["largest_direct_delta_ns"] = max((o["direct_delta_ns"] for o in options), default=None)
    useful = [o for o in options if o["direct_delta_ns"] >= GAP
              and o["first_direct_ns"] >= verified["first"]["own_excess_ns"]]
    if useful:
        best = min(useful, key=lambda o: (len(o["selected"]), -o["direct_delta_ns"], o["selected"]))
        summary.update(best, eligible_for_design=True, reason="controlled_falsification_only",
                       signature=signature(first))
    return summary


def pricing(row, families, signature, on):
    """One future child. Requires upstream identity, answer, custody and tap checks as well."""
    obs = P.inspect(row)
    trace, prime = row["trace"], row["prime"]
    check(type(prime) is dict and set(prime) == {"on","mask","hits","commits","cpu_ns",
        "begin_ns","end_ns","startup_ns","until_ns"}, "prime schema")
    mask = sum(1 << (f-1) for f in families)
    check(prime["on"] is on and type(prime["mask"]) is int and prime["mask"] == mask
          and type(prime["commits"]) is int and prime["commits"] == 0, "wrong mode or GPU work")
    cpu = prime["cpu_ns"]
    check(P.vector(cpu, 6) and sorted(cpu) == cpu and cpu[0] == 0 and cpu[-1] > 0, "CPU clocks")
    start, end, boot, until = (prime[k+"_ns"] for k in ("begin", "end", "startup", "until"))
    between = trace["between_ns"]
    wall = row["end"]["monotonic_ns"]-row["start"]["monotonic_ns"]
    check(all(type(v) is int for v in [start,end,boot,until])
          and 0 < start <= end <= boot < boot+between
          and boot+between+row["result"]["warm"]["phase"]["elapsed_ns"]["native_return"] <= until
          <= boot+between+trace["stop_ns"] <= wall, "startup or report outside child")
    check(signature["requests"] == trace["requests"][1:]
          and signature["dispatches"] == sum(c[1] for c in trace["commands"]), "changed work")
    counts = [trace["requests"][2][i] for i in families]
    hits = [0]*7
    if on:
        check(end > start and cpu[2] > cpu[1], "unmeasured prime")
        for k, count in zip(families, counts):
            hits[k] = count
        for turn, op, f, a, b in trace["calls"]:
            if f in families and op in (1, 2, 3):
                check(turn == 0 and start <= a+boot < b+boot <= end, "creation outside priming")
    check(P.vector(prime["hits"], 7) and prime["hits"] == hits, "missing keyed PSO hit")
    direct = exposure(row, families, enabled=on)
    check(direct is not None, "no attributable trace")
    fresh = row["result"]
    cost = end-start
    pre_submit = min(c[2] for c in trace["commands"] if c[1]) - fresh["warm"]["phase"]["elapsed_ns"]["graph"]
    return dict(on=on, startup_ns=boot, prime_wall_ns=cost, prime_cpu_ns=cpu[2]-cpu[1],
                setup_cpu_ns=cpu[3], process_cpu_to_report_ns=cpu[-1],
                initial_cpu_ns=cpu[4]-cpu[3], follow_cpu_ns=cpu[5]-cpu[4],
                first_request_id_ns=round(fresh["ttft_s"]*1e9),
                entry_to_first_id_ns=boot+round(fresh["ttft_s"]*1e9),
                entry_to_first_text_ns=boot+round(fresh["first_text_s"]*1e9),
                follow_id_ns=round(fresh["warm"]["ttft_s"]*1e9),
                follow_visible_ns=obs["visible_ns"], exclusive_direct_ns=direct, pre_submit_ns=pre_submit,
                follow_id_with_prime_ns=cost+round(fresh["warm"]["ttft_s"]*1e9),
                follow_visible_with_prime_ns=cost+obs["visible_ns"],
                entry_to_follow_visible_ns=boot+between+obs["visible_ns"], child_elapsed_ns=wall)


def compare(off, on):
    visible = off["follow_visible_ns"] - on["follow_visible_ns"]
    exclusive = off["exclusive_direct_ns"] - on["exclusive_direct_ns"]
    earlier = off["pre_submit_ns"] - on["pre_submit_ns"]
    # Charge the entire prime, not just its compiler intervals. No credit for
    # the baseline instrumentation call, or for independent cold-start noise.
    ceiling = min(visible, exclusive, earlier) - on["prime_wall_ns"]
    checks = dict(observed_miss=off["follow_visible_ns"] >= P.TARGET,
                  clears=on["follow_visible_ns"] < P.TARGET,
                  charged_under_target=on["follow_visible_with_prime_ns"] < P.TARGET,
                  substantial=min(visible, exclusive, earlier) >= GAP,
                  gain_after_charge=ceiling > 0,
                  faster_through_text=on["entry_to_follow_visible_ns"] < off["entry_to_follow_visible_ns"],
                  first_text_protected=on["entry_to_first_text_ns"] <= off["entry_to_first_text_ns"],
                  cpu_protected=on["process_cpu_to_report_ns"] <= off["process_cpu_to_report_ns"],
                  child_wall_protected=on["child_elapsed_ns"] <= off["child_elapsed_ns"])
    return dict(raw_gain_ns=visible, capped_gain_after_prime_ns=ceiling,
                failed=[k for k, ok in checks.items() if not ok])


def assess(folder, pin, evidence, rows, trial_pin, binary):
    """Secondary check on already authenticated future rows. Never promotes a build."""
    gate = prerequisite(folder, pin, evidence)
    check(gate["eligible_for_design"] and P.sha(trial_pin) and P.sha(binary)
          and trial_pin not in (pin, evidence, "0"*64)
          and binary not in (P.S.STOCK_PIN, gate["parent_binary"], "0"*64, trial_pin)
          and len(rows) == 4, "unavailable parent or pilot")
    _, ref, _ = P.F.archives()
    charged, prev, swaps = [], 0, rows[0]["start"]["swapouts_pages"]
    for i, (row, on) in enumerate(zip(rows, ORDER)):
        check(set(row)=={"pin","arm","index","binary","ac_observations","stable","start","end",
                         "result","trace","prime"}, "row schema")
        check(row["pin"] == trial_pin and row["binary"] == binary and row["arm"] == "phase"
              and type(row["index"]) is int and row["index"] == i and row["stable"] is True
              and type(row["ac_observations"]) is int and row["ac_observations"] >= 2, "trial identity")
        _, elapsed = P.F.validate(row["result"], ref, "phase")
        a, b = row["start"], row["end"]
        for point in (a, b):
            check(set(point) == {"monotonic_ns","unix_ns","swapouts_pages","power"}
                  and all(type(v) is int for k,v in point.items() if k != "power")
                  and point["power"] == "AC Power" and point["swapouts_pages"] == swaps >= 0, "custody")
        d = b["monotonic_ns"]-a["monotonic_ns"]
        check(prev < a["monotonic_ns"] and elapsed <= d <= P.F.LIMIT_NS
              and abs(d-(b["unix_ns"]-a["unix_ns"])) < 100_000_000, "child clocks")
        prev = b["monotonic_ns"]
        charged.append(pricing(row, gate["selected"], gate["signature"], on))
    pairs = [compare(charged[i], charged[j]) for i, j in ((0,1),(3,2))]
    return dict(observations=charged, pairs=pairs,
                survives_falsification=all(not pair["failed"] for pair in pairs),
                promotion=False, launch=False, fallback="unchanged_stock")


def args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--evidence", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    a = args()
    print(json.dumps(prerequisite(a.parent, a.pin, a.evidence), sort_keys=True))
