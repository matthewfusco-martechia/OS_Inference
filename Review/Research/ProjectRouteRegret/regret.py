"""Counterfactual timing rank on AC-02 only. No grants, execution or compilation."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
PINS = {
    "ProjectRouteEvidence/generate.py": "5472199032c22f246dac5ece2850916c9c99d3e2671db8e8e010a4c38fb34c9a",
    "ProjectColdAdmission/replay.py": "c22f73ed284923ee597ceadb9da440f4c17fdde5e7054f533862dd4173623a03",
    "ProjectRouteBudget/result.json": "92a6b8d08bc971d969a80093a96a687b039673dc107327fb82d255d019749c8d",
    "ProjectAdaptiveDispatch/Policy.cpp": "6ac35d2fb0051d042394a67137eb9a44b98f7e0af00c808ba9ed2ca0d5710bc7",
}
PROCESS = 12 << 30
KV = 2560 << 20
CHAT = 2560 * 46080
MAPPING = 8307916800
OUTSIDE = (960+64) << 20
ARMS = ("original", "current")
TASKS = ("dictionary", "logbook")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


class Key(NamedTuple):
    host: str
    power: str
    ram_bytes: int
    n: int
    width: int
    limit: int
    checkpoint: str
    tokenizer: str
    execution: str
    builds: tuple  # two (build, binary SHA, settings SHA) tuples
    allocated: int
    reused: int = 0
    bits: int = 4
    group: int = 64
    page: int = 16384


class Prior(NamedTuple):
    key: Key
    ns: tuple
    floor: tuple


class Pair(NamedTuple):
    label: str
    first: str
    prior: Prior
    slots: tuple
    score: int
    outcome: str


def shortlist(expected, request, history):
    """Receives anonymized *completed calibration* pairs from one matched profile.

    A ranking is only an offline preference. Missing evidence returns fallback.
    """
    if type(request) is not Key or request != expected or any(
            type(v) is not type(w) for v, w in zip(request, expected)):
        return "existing_policy"
    check(all(type(p) is Prior and p.key == expected and len(p.ns) == len(p.floor) == 2
              and all(type(v) is int and v > 0 for v in p.ns + p.floor) for p in history), "bad prior")
    if any(alarms(expected.allocated, floor) for p in history for floor in p.floor):
        return "defer"
    if len(history) < 2 or any(p.ns[1] >= p.ns[0] for p in history):
        return "original"
    return "current"


def alarms(allocated, floor, *, kv=KV, chat=CHAT, process=PROCESS, host=PROCESS, outside=0):
    """Necessary vetoes only. A lack of alarms cannot confirm available capacity."""
    check(all(type(v) is int and 0 <= v < 2**64 for v in
              (allocated, floor, kv, chat, process, host, outside))
          and allocated in (9728*46080, 33792*46080) and floor > 0, "budget")
    process_floor = max(allocated + MAPPING, floor)
    return [reason for reason, reject in (
        ("chat", chat < CHAT), ("kv", allocated+chat > kv),
        ("process", process_floor >= min(PROCESS, process)),
        ("host", process_floor+chat+outside > host)) if reject]


def pairs(profile, raw, cold, ns, completion):
    n = profile["n"]
    key = Key(profile["host"], profile["power"], profile["ramBytes"], n, profile["width"],
              profile["outputLimit"], profile["checkpoint"], profile["tokenizer"], profile["execution"],
              (profile["original"], profile["current"]), profile["allocatedKV"])
    check((n, key.width) in ((8192,2048),(32704,2044)) and key.limit == 64
          and (key.host, key.power, key.ram_bytes) == ("Apple M5 Pro", "AC Power", 48 << 30)
          and key.allocated == (9728 if n == 8192 else 33792)*46080
          and profile["researchOnly"] is True and profile["hostAttested"] is False, "profile")
    slot = 2 if n == 8192 else 12
    check(len(cold) == 8 and [r["index"] for r in cold] == list(range(slot, slot+8)), "missing slots")
    out = []
    for i in range(0, 8, 2):
        a, b = cold[i:i+2]
        name = a["name"].split("-")
        doc, first, size, rep = name
        by_arm = {r["arm"]:r for r in (a,b)}
        check(doc in TASKS and first == a["arm"] and set(by_arm) == set(ARMS)
              and size == str(n) and rep in ("1","2"), "crossed pair")
        times, floors = [], []
        for j, arm in enumerate(ARMS):
            item = by_arm[arm]
            tag = f"{doc}-{arm}-{n}-{rep}"
            check(tag == item["name"] and item["binary"] == key.builds[j][1] and item["n"] == n,
                  "slot or build")
            row = raw[tag]["row"]
            check(row["completed"] is True and row["reused_tokens"] == row["swapouts_pages"] == 0
                  and (row["prompt_sha256"],row["tokens_sha256"]) == profile[doc]
                  and row["cache_allocated_bytes"] == item["allocated_bytes"] == key.allocated
                  and row["binary_sha256"] == item["binary"] and len(row["token_ids"]) == 64
                  and bool(row["marker"]) == (arm == "current"), "observation")
            grade = row["correct_positions"], row["exact_answer"], row["token_ids"]
            if j == 0:
                baseline = grade
            check(grade == baseline, "parity")
            times.append(ns(row["ttft_s"]))
            floors.append(max(item["sampled_bytes"], item["rss_bytes"], key.allocated+MAPPING))
        outcome = completion(grade[2],grade[1],first_id_s=row["ttft_s"])["outcome"]
        out.append(Pair(doc, first, Prior(key,tuple(times),tuple(floors)),
                        (a["index"],b["index"]), grade[0], outcome))
    check({(p.label,p.first) for p in out} == {(d,f) for d in TASKS for f in ARMS}, "imbalance")
    check(sum(p.prior.ns[0] for p in out) == profile["originalNs"]
          and sum(p.prior.ns[1] for p in out) == profile["currentNs"], "TTFT")
    return key, out


def pct(a, b):
    return round(100 * (a-b)/a, 5)


def outcome(tests, choices):
    check(len(tests) == len(choices) > 0 and all(c in ARMS for c in choices), "missing decision")
    left = sum(p.prior.ns[0] for p in tests)
    right = sum(p.prior.ns[1] for p in tests)
    selected = [p.prior.ns[ARMS.index(a)] for p, a in zip(tests, choices)]
    cost = sum(selected)
    return dict(pairs=len(tests), current=choices.count("current"), chosen_ns=cost,
                saved_vs_original_pct=pct(left,cost), delta_vs_original_ns=cost-left,
                delta_vs_current_ns=cost-right, regret_vs_pair_min_ns=cost-sum(min(p.prior.ns) for p in tests),
                worst_pair_delta_vs_current_ns=max(s-p.prior.ns[1] for p,s in zip(tests,selected)))


def contrast(key, train, test):
    # Lock the single decision before looking at any test costs.
    history = [p.prior for p in train]
    pick = shortlist(key, key, history)
    check(history and test and {s for p in train for s in p.slots}.isdisjoint(
          s for p in test for s in p.slots), "fold leak")
    fits = [max(v.floor[i] for v in history) for i in (0,1)]
    held = [max(p.prior.floor[i] for p in test) for i in (0,1)]
    under = [max(0, b-a) for a,b in zip(fits,held)]
    savings = [p.prior.ns[0]-p.prior.ns[1] for p in test]
    return dict(train_pairs=len(history), selected=pick, **outcome(test,[pick]*len(test)),
                worst_pair_saving_ns=min(savings), training_min_saving_ns=min(p.ns[0]-p.ns[1] for p in history),
                known_host_example_would_veto=bool(alarms(key.allocated, max(fits), outside=OUTSIDE)),
                held_peak_excess_bytes=under, paired_allowance_excess_bytes=max(0,max(held)-max(fits)))


def analysis(key, panel):
    check(len(panel)==4 and len({slot for p in panel for slot in p.slots})==8
          and all(p.prior.key == key for p in panel), "pair count")
    docs = {d:contrast(key,[p for p in panel if p.label!=d],[p for p in panel if p.label==d])
            for d in TASKS}
    orders = {a:contrast(key,[p for p in panel if p.first!=a],[p for p in panel if p.first==a])
              for a in ARMS}
    both = [shortlist(key,key,[q.prior for q in panel if p.label!=q.label and p.first!=q.first])
            for p in panel]
    prior = []
    chronological = []
    for p in panel:
        chronological.append(shortlist(key,key,prior))
        prior.append(p.prior)
    peak = [max(p.prior.floor[i] for p in panel) for i in (0,1)]
    rules = {}
    for i, arm in enumerate(ARMS):
        rules[arm] = dict(process_veto_floor_bytes=peak[i],
            margin_to_strict_process_bytes=PROCESS-1-peak[i],
            host_with_chat_margin_excluding_unknowns_bytes=PROCESS-peak[i]-CHAT,
            existing_example_host_margin_bytes=PROCESS-peak[i]-CHAT-OUTSIDE,
            floor_only_alarms=alarms(key.allocated,peak[i]),
            existing_example_alarms=alarms(key.allocated,peak[i],outside=OUTSIDE))
    gains = [p.prior.ns[0]-p.prior.ns[1] for p in panel]
    current = outcome(panel,["current"]*4)
    original = outcome(panel,["original"]*4)
    return dict(
        routes=[v[0] for v in key.builds],
        observations=[dict(slots=p.slots, document=p.label, first=p.first, ttft_ns=p.prior.ns,
                           process_floor_bytes=p.prior.floor, fields_correct=p.score, answer=p.outcome)
                      for p in panel],
        per_arm=dict(requests=len(panel), pairs_with_all_64_equal=len(panel),
            correct=sum(p.outcome=="correct" for p in panel), wrong=sum(p.outcome=="wrong" for p in panel),
            truncated=sum(p.outcome=="truncated" for p in panel), fields=sum(p.score for p in panel),
            fields_total=8*len(panel), timed_active_hashes=0, separate_dictionary_audit_pairs=1,
            separate_logbook_audit_pairs=0, fallback_count=None),
        static_alternative=current, static_original=original,
        meets_original_pct_target={str(pct):current["chosen_ns"]*100 <= (100-pct)*original["chosen_ns"]
                                   for pct in (30,60)},
        worst_paired_gain_ns=min(gains), worst_paired_gain_pct=min(pct(*p.prior.ns) for p in panel),
        any_order_gap_ns=min(p.prior.ns[0] for p in panel)-max(p.prior.ns[1] for p in panel),
        held_document=docs, held_first_arm=orders,
        worst_held_document_saved_pct=min(x["saved_vs_original_pct"] for x in docs.values()),
        worst_held_order_saved_pct=min(x["saved_vs_original_pct"] for x in orders.values()),
        held_document_and_order=outcome(panel,both),
        chronological=dict(decisions=chronological,
            other_arm_ttft_to_acquire_first_two_pairs_ns=sum(p.prior.ns[1] for p in panel[:2]),
            **outcome(panel, chronological)),
        required_kv_with_chat_bytes=key.allocated+CHAT, safety=rules, live_qualified=False)


def replay():
    for name, pin in PINS.items():
        path = ROOT/name
        check(path.resolve()==path and sha256(path.read_bytes()).hexdigest() == pin, "source drift")
    cold = runpy.run_path(str(ROOT/"ProjectColdAdmission/replay.py"))["review"]()
    g = runpy.run_path(str(ROOT/"ProjectRouteEvidence/generate.py"))
    args = g["L"]["inputs"]()
    profiles = g["profiles"](*args)
    proof = json.loads((ROOT/"ProjectRouteBudget/result.json").read_bytes())["proof"]
    check(cold["plan"] == g["PLAN"] == proof["ac_plan"] and cold["authorized"] is False
          and cold["disposition"] == "NotBounded" and proof["required_model_bytes"] == MAPPING
          and cold["process_limit_exclusive"] == PROCESS and cold["kv_limit"] == KV
          and len(cold["observations"]) == 16, "missing safeguards")
    results = {}
    for p in profiles:
        check(p["checkpoint"] == proof["checkpoint"], "checkpoint")
        rows = [r for r in cold["observations"] if r["n"] == p["n"]]
        key, panel = pairs(p, args[2], rows, g["ns"], g["L"]["completion"])
        results[str(key.n)] = analysis(key, panel)
    return dict(schema=1, plan=g["PLAN"], host=profiles[0]["host"], power=profiles[0]["power"],
                declared_ram_bytes=profiles[0]["ramBytes"], mapping_floor_bytes=MAPPING,
                protected_chat_kv_bytes=CHAT, process_exclusive_bytes=PROCESS,
                existing_example_other_plus_chat_scratch_bytes=OUTSIDE, lengths=results,
                verified_process_bounds=None, host_attested=False, live_decision="existing_policy",
                trials_authorized=0, complete_timed_state=False,
                strict_quality_pass=all(r["per_arm"]["correct"]==4 for r in results.values()))


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, indent=2))
