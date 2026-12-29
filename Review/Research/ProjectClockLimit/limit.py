"""Conservative reporting over authenticated observer v2 and ClockAccuracy dictionaries."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re


ARMS = ("original", "mlx", "llama")
TASKS = ("dictionary", "logbook", "program", "routing")
ORDER = (("original", "-", "llama", "mlx"), ("-", "mlx", "original", "llama"),
         ("mlx", "llama", "-", "original"), ("llama", "original", "mlx", "-"))
SCHEDULE = [(n, policy, task, arm, offset+4*t+k)
            for n, offset in ((8192, 0), (32704, 16)) for policy in ("forced", "natural")
            for t, task in enumerate(TASKS) for k, arm in enumerate(ORDER[t]) if arm != "-"]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()+b"\n"


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def guards(ledger, pin, expected, observed):
    require(digest(ledger) == expected and set(ledger) == {"schema", "pin", "entries"}
            and type(ledger["schema"]) is int and ledger["schema"] == 1 and ledger["pin"] == pin
            and type(ledger["entries"]) is list, "outer ledger identity")
    by_slot = {}
    last = -1
    for entry in ledger["entries"]:
        if entry.get("kind") == "set_e_prefix":
            require(last == -1 and observed >= 3 and encode(entry) == encode(
                dict(kind="set_e_prefix", first=0, last=2, returncode=0)), "invalid supervised prefix")
            for i in range(3):
                by_slot[i] = ("set_e_prefix", None, "passed")
            last = 2
        else:
            require(set(entry) == {"kind", "sequence", "returncode"} and entry["kind"] == "slot",
                    "invalid outer entry")
            i, code = entry["sequence"], entry["returncode"]
            require(type(i) is int and last < i < observed and type(code) is int and -255 <= code <= 255,
                    "duplicate, reordered or unobserved outer slot")
            by_slot[i] = ("slot", code, "failed" if code else "passed")
            last = i
    return by_slot


def outcome(r):
    if not r["attempted"]:
        return r["status"]
    if not r.get("execution_ok"):
        return "failed"
    if r["stop_index"] is None:
        return "capped_exact" if r["exact"] else "capped_wrong"
    ok = r["exact"] and r["launch_to_visible_ns"] is not None
    return "correct" if ok else "wrong_stopped"


def compare(left, right):
    pairs = list(zip(left, right))
    both = [(a,b) for a,b in pairs if a["guarded_correct"] and b["guarded_correct"]]
    def order(ps):
        return {key: [a["task"] for a,b in ps if (a["sequence"] < b["sequence"]) is side]
                for key, side in (("left_first", True), ("right_first", False))}
    rows = left + right
    reasons = []
    for label, test in (
        ("missing_outer", lambda r: r["outer"] == "unknown"),
        ("failed_outer", lambda r: r["outer"] == "failed"),
        ("excluded", lambda r: r["disposition"] == "over_budget"),
        ("unrun", lambda r: r["disposition"] == "unrun"),
        ("failed", lambda r: r["disposition"] == "failed"),
        ("wrong", lambda r: r["disposition"] in ("wrong_stopped", "capped_wrong")),
        ("capped", lambda r: r["disposition"].startswith("capped")),
        ("archive_drift", lambda r: r.get("archived_ids_match") is False),
        ("prefix_unconfirmed", lambda r: r["prefix"] != "agree")):
        if any(test(r) for r in rows):
            reasons.append(label)
    if len(both) < 4:
        reasons.append("incomplete_correct_pairs")
    attempted = [(a,b) for a,b in pairs if a["attempted"] and b["attempted"]]
    if len(order(attempted)["left_first"])*2 != len(attempted):
        reasons.append("attempt_order_imbalance")
    if len(order(both)["left_first"])*2 != len(both):
        reasons.append("correct_subset_order_imbalance")
    if "llama" in (left[0]["arm"], right[0]["arm"]):
        reasons.append("different_weight_quantization")
    if left[0]["policy"] == "forced":
        reasons.append("forced_work_is_not_natural_completion")
    # Each task has exactly one ordered pair per policy, even when all four succeed.
    reasons.extend(["different_kv_or_execution", "no_within_task_reversal"])
    return dict(scheduled=order(pairs), attempted=order(attempted), guarded_correct=order(both),
                blockers=reasons, favorable_timing_eligible=False)


def review(report, scorecard, ledger, ledger_sha256):
    """Call after observer.replay and score.review. External guard custody is separate."""
    pin, observed = report["pin"], report["observed"]
    require(all(re.fullmatch("[0-9a-f]{64}", report[k]) and report[k] != "0"*64
                for k in ("pin","evidence")) and type(observed) is int and 0 <= observed <= 48
            and len(report["rows"]) == 48 and scorecard["observed_positions"] == observed
            and all(encode(report[k]) == encode(scorecard[k])
                    for k in ("pin","evidence","complete","terminal","prefix"))
            and scorecard["units"] == "ns" and scorecard["peak_exclusive_bytes"] == 12 << 30
            and all(x["eligible_for_claims"] is x["release"] is False for x in (report,scorecard)),
            "observer and scorecard mismatch")
    outer = guards(ledger, pin, ledger_sha256, observed)
    rows, blocks = [], {}
    for i, (r, slot) in enumerate(zip(report["rows"], SCHEDULE)):
        require(encode([r[k] for k in ("sequence","n","policy","task","arm","index")])
                == encode([i,*slot]), "changed ordering")
        n, policy, task, arm, index = slot
        key = f"{n}/{policy}/{arm}"
        label = outcome(r)
        require(label == scorecard["groups"][key]["task_disposition"][task]
                and r["attempted"] is (i < observed and label != "over_budget")
                and r.get("credit",False) is (label == "correct"), "task join")
        source, code, status = outer.get(i, (None,None,"unknown" if i < observed else "unobserved"))
        require(source != "set_e_prefix" or r.get("execution_ok") is True,
                "prefix contradicted by observer failure")
        row = dict(r, disposition=label, prefix=report["prefix"][str(index)], outer_source=source,
                   outer_returncode=code, outer=status,
                   guarded_valid=r.get("execution_ok") is True and status=="passed",
                   guarded_correct=label=="correct" and status=="passed")
        rows.append(row)
        blocks.setdefault(key,[]).append(row)
    groups = {}
    for key, block in blocks.items():
        g = scorecard["groups"][key]
        known = [r["elapsed_ns"] for r in block if r.get("elapsed_ns") is not None]
        require(g["scheduled"] == 4 and g["attempted"] == sum(r["attempted"] for r in block)
                and g["unknown_attempt_costs"] == g["attempted"]-len(known)
                and g["observed_elapsed_ns"] == (sum(known) if known else None)
                and g["all_attempts_elapsed_ns"] == (sum(known) if len(known)==4 else None)
                and g["stopped_correct"] == sum(r["disposition"]=="correct" for r in block), "cost join")
        groups[key] = dict(observation=g, guarded_valid=sum(r["guarded_valid"] for r in block),
                           guarded_correct=sum(r["guarded_correct"] for r in block),
                           outer={s:sum(r["outer"]==s for r in block)
                                  for s in ("passed","failed","unknown","unobserved")})
    comparisons = {f"{key}/{a}-{b}":compare(blocks[key+"/"+a],blocks[key+"/"+b])
                   for key in ("8192/forced","8192/natural","32704/forced","32704/natural")
                   for a,b in combinations(ARMS,2)}
    return dict(schema=1, pin=pin, evidence=report["evidence"], ledger_sha256=ledger_sha256,
                ledger=ledger, observed=observed, observer_complete=report["complete"],
                terminal=report["terminal"], units="ns", rows=rows, groups=groups,
                comparisons=comparisons, eligible_for_claims=False, release=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("report","scorecard","ledger"):
        p.add_argument(k,type=Path)
    p.add_argument("--ledger-sha256",required=True)
    a = p.parse_args()
    raw = a.ledger.read_bytes()
    require(raw == encode(json.loads(raw)), "noncanonical outer ledger")
    print(json.dumps(review(json.loads(a.report.read_bytes()), json.loads(a.scorecard.read_bytes()),
                            json.loads(raw), a.ledger_sha256), sort_keys=True, allow_nan=False))
