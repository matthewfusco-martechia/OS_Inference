"""Replay strict retrieval losses on a closed inventory of released synthetic outputs."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import random
import re

BANK = Path(__file__).resolve().parents[2] / "docs/prefill/project-cycle2/evidence"
BASE, ORDER, FAST, AC = "k32-02", "order-01", "fast-k32-02", "ac-02"
SMOKE, SHARED, CAP = "c-smoke-32704-01", "sharedk32-32704-01", "rc-32704-01"
INDEX = {
    BASE: "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b",
    ORDER: "e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c",
    FAST: "80c1c38600a6c07146e4125ee11d45cd8d02fafcfa0161baf6499b8231d014a1",
    AC: "707b523d0452a67d4f7ccab635e695c47973cba2a57dca1d0a6f7ec0ee94bc0b",
    SMOKE: "0cae81aa6162869a3478fff980ad5a325dc470c0fc80a8b48adc1f2b714762cf",
    SHARED: "7073e6800a72bce689c3fe8ada085e623abd040cd0b56ef839a5b426a1d89386",
    CAP: "35be0132fc24f603a25101901b34755811039f45b706bbd65bbde21ab98074da",
}
MODEL = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
RUBRICS = "6746847c232796fda02f51c17c1d5ff4ba772169f56cb9a8a4813518e158c0d3"
N, STOPS = 32704, (151643, 151645)
G, K = "g64", "k32"
FIELDS = "early middle late private".split()
STATIONS = "Alder Birch Cedar Elm Hazel Maple Oak Pine".split()
SEEDS = dict(archive_dictionary=523649717, archive_logbook=523649910,
             held_out_dictionary=731938404, held_out_logbook=731938597)
# All observed non-space, non-digit pieces before stop break the bare list grammar.
OTHER = {39,68326,25,2303,34,33215,2227,273,47,641,68,85839,32,76869,39087,271,482,6582,76}


def check(test, why):
    if not test:
        raise ValueError(why)


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def same(actual, expected):
    check(compact(actual) == compact(expected), "inconsistent record or score")


def sha(data):
    return sha256(data).hexdigest()


def read(path, pin):
    check(path.resolve(strict=True) == path and 0 < path.stat().st_size < 4 << 20, "unsafe input")
    data = path.read_bytes()
    check(sha(data) == pin, "unregistered evidence")
    return json.loads(data)


def archive(root, name):
    base = root / name
    idx = read(base / "index.json", INDEX[name])
    files, proof = idx["files"], idx["study"]
    get = lambda key: read(base / "data" / key, files[key])
    key = "records/plan.json" if name == AC else "plan.json"
    same([proof["pin"], proof["stopped"]], [files[key], False])
    if name == SMOKE:
        same(files["registry.json"], proof["evidence"])
        reg = get("registry.json")
        same(reg["files"], {k: files[k] for k in reg["files"]})
    elif name != AC:
        same(proof["evidence"], sha(compact(files) + b"\n"))
    p, report = get(key), read(base / "verified.json", idx["report_sha256"])
    checkpoint = p.get("assets", {}).get("checkpoint_sha256", p.get("checkpoint_sha256", p.get("checkpoint")))
    same(checkpoint["checkpoint_sha256"] if name == AC else checkpoint, MODEL)
    if name != AC:
        same([report["complete"], report.get("pin", report.get("plan_sha256"))], [True, proof["pin"]])
    return p, report, get


def classify(ids, gold):
    """Characterize the first-stop prefix only. Never synthesize a continuation."""
    check(type(ids) is list and len(ids) == 64 and all(type(x) is int and 0 <= x < 151936 for x in ids),
          "forced budget")
    wanted = list(gold.values())
    check(len(set(wanted)) == len(gold) and all(re.fullmatch("[0-9]{6}", x) for x in wanted), "rubric")
    n = next((i for i, x in enumerate(ids) if x in STOPS), 64)
    pre = ids[:n]
    check(all(15 <= x <= 24 or x == 220 or x in OTHER for x in pre), "unknown visible token")
    text = "".join(str(x-15) if 15 <= x <= 24 else " " if x == 220 else "#" for x in pre)
    runs = re.findall(r"[0-9]+", text)
    whole = [v for v in runs if len(v) == 6]
    positional = lambda xs: {k: xs[i:i+1] == [v] for i, (k, v) in enumerate(gold.items())}
    fields, raw = positional(whole), positional(runs)
    present = {k: v in whole for k, v in gold.items()}
    strict, stopped = text.split() == wanted, n < 64
    final_only = stopped and text.split() == wanted[:-1]
    final = ("on_slot" if runs[len(wanted)-1:len(wanted)] == wanted[-1:] else
             "earlier" if wanted[-1] in runs[:len(wanted)-1] else
             "later" if wanted[-1] in runs else "absent")
    malformed = [i+1 for i, x in enumerate(runs) if len(x) != 6]
    novel = [i+1 for i, x in enumerate(runs) if len(x) == 6 and x not in wanted]
    status = ("cap" if not stopped else "exact" if strict else "last_only" if final_only else
              "grammar_only" if runs == wanted else "malformed" if malformed else
              "other_literal" if novel else "identity_or_order")
    # First difference from the ordinary one-space form, never used to grade whitespace.
    canonical = " ".join(wanted)
    difference = next((j for j, (a, b) in enumerate(zip(text, canonical)) if a != b),
                      min(len(text), len(canonical)) if text != canonical else None)
    return dict(status=status, strict=strict, stopped=stopped, stop_index=n if stopped else None,
                stop_id=ids[n] if stopped else None,
                format_ok="#" not in text and not malformed and len(runs)==len(wanted),
                first_canonical_difference=difference, labels="#" in text, malformed=malformed,
                other_literal=novel, final=final, missing_slot=len(runs) < len(wanted),
                fields=fields, raw=raw, present=present, runs=runs)


class Ledger:
    """A full prompt-file digest names one demand. Only an anchored free run can introduce it."""
    def __init__(self):
        self.cases, self.states, self.sources, self.coverage = {}, {}, Counter(), Counter()

    def add(self, prompt, name, arm, ids, source, *, anchor=None, natural=False, state=None, solo=True):
        check(arm in (G, K) and type(natural) is bool and re.fullmatch("[0-9a-f]{64}", prompt), "identity")
        allowed = (SMOKE, CAP, "ac-original", "ac-current") if arm == G else (SHARED, "fast-reference", "fast-native")
        check(source in (BASE, ORDER, *allowed), "outside free-output inventory")
        if anchor is not None:
            check(source in (BASE, ORDER, CAP) and not natural, "control scope")
            item = self.cases.setdefault(prompt, dict(name=name, gold=anchor, arms={}))
            same([name, list(anchor.items())], [item["name"], list(item["gold"].items())])
            if arm not in item["arms"]:
                item["arms"][arm] = (ids, classify(ids, anchor), Counter())
        check(prompt in self.cases and arm in self.cases[prompt]["arms"], "unmatched control")
        item = self.cases[prompt]
        same(item["name"], name)
        original, grade, count = item["arms"][arm]
        if natural:
            check(grade["stopped"] and source in (SMOKE, SHARED), "unmatched natural stop")
            same(ids, original[:grade["stop_index"] + 1])
        else:
            same(ids, original)  # Include every forced ID beyond stop.
        if source in (SMOKE, SHARED, CAP):
            check(type(state) is str, "missing state")
        if state is not None:
            check(re.fullmatch("[0-9a-f]{64}", state) and state != "0"*64, "invalid state")
            same(state, self.states.setdefault((prompt, arm, natural), state))
        count[(source, natural)] += 1
        self.sources[source] += 1
        self.coverage[("solo_" if solo else "service_")+("natural" if natural else "forced")] += 1
        return grade


def gather(root):
    ledger = Ledger()
    base, report, load = archive(root, BASE)
    jobs = base["jobs"]
    for j in jobs[2:]:
        i, name = j["index"], j["name"]
        arm = G if j["group"] == 64 else K
        pair = report["pairs"][i//2]
        old = pair["control" if arm == G else "candidate"]
        same([pair["n"], pair["name"], old["group"]], [N, name, j["group"]])
        if name in SEEDS:
            rng = random.Random(SEEDS[name])
            codes = list(map(str, rng.sample(range(100000,1000000), 8)))
            gold = {STATIONS[t]: codes[t] for t in rng.sample(range(8), 8)}
        else:
            gold = {k: old["expected"][k] for k in FIELDS}
        same(gold, old["expected"])
        ids = output(load, j, arm)
        z = ledger.add(j["prompt_file_sha256"], name, arm, ids, BASE, anchor=gold)
        same([z["stop_id"], z["format_ok"]], [old["stop_id"], old["format_ok"]])
        same([z["fields"], z["raw"], z["runs"], z["strict"], z["stop_index"], sha(compact(ids))],
             [old["fields"], old["raw_slot_correct"], old["raw_runs"], old["exact"],
              old["visible_ids"] if old["stopped"] else None, old["predictions_sha256"]])
    p, rep, get = archive(root, ORDER)
    same([p["parent_pin"], p["parent_evidence"]], [report["plan_sha256"], report["evidence_sha256"]])
    book = ledger.cases[jobs[12]["prompt_file_sha256"]]["gold"]
    for j, old in zip(p["jobs"], rep["cases"], strict=True):
        name = "archive_logbook" if j["name"] == "original" else j["name"]
        keys = [STATIONS[x] for x in j["order"]]
        ids = output(get, j, j["group"])
        z = ledger.add(j["prompt_file_sha256"], name, j["group"], ids, ORDER,
                       anchor={k: book[k] for k in keys})
        same([z["stop_id"], z["format_ok"]], [old["stop"], old["format_ok"]])
        same([keys, z["strict"], z["stop_index"], sha(compact(ids))],
             [sorted(old["slots"], key=lambda k: old["slots"][k]["slot"]), old["exact"],
              old["visible_ids"] if old["stop"] else None, old["predictions_sha256"]])
        for key, slot in old["slots"].items():
            same([z[v][key] for v in ("fields","raw","present")],
                 [slot["official"], slot["raw_slot"], slot["anywhere"]])
    p, rep, get = archive(root, FAST)
    same(p["screen"]["plan"], report["plan_sha256"])
    for j, old in zip(p["jobs"], rep["rows"], strict=True):
        ids = output(get, j, K)
        tag = "fast-" + j["arm"]
        z = ledger.add(j["prompt_file_sha256"], j["name"], K, ids, tag)
        same([z["fields"], z["strict"], sha(compact(ids))], [old["fields"], old["strict"], old["ids_sha256"]])
    p, _, get = archive(root, AC)
    for doc in ("dictionary", "logbook"):
        for arm in ("original", "current"):
            for i in (1, 2):
                row = get(f"records/{doc}-{arm}-32704-{i}.json")["row"]
                same([row["completed"], row["n"], row["binary_sha256"], row["cache_bits"],
                      row["reused_tokens"], row["tokens_sha256"]],
                     [True, N, p["variants"][str(N)][arm]["binary"], 4, 0, sha(compact(row["token_ids"]))])
                z = ledger.add(row["prompt_sha256"], "archive_"+doc, G, row["token_ids"], "ac-"+arm)
                same([z["strict"], sum(z["fields"].values())], [row["exact_answer"], row["correct_positions"]])
    _service(ledger, root)
    return ledger


def output(get, job, arm):
    raw = get(f"{job['index']:02}.result.json")
    same([job["n"], raw["kv_bits"], raw["reused_tokens"], raw["kv_group_size"]],
         [N, 4, 0, 64 if arm == G else {"key":32,"value":64}])
    return raw["token_ids"]


def _service(ledger, root):
    for study, arm in ((SMOKE, G), (SHARED, K)):
        p, _, get = archive(root, study)
        same([p["n"], p["reserve"]], [N, 2560*(46080 if arm == G else 48640)])
        for i, cmd in enumerate(p["commands"]):
            if i in (2,5):  # Different short private ticket
                continue
            events = get(f"{i:02}.json")["events"]
            same([e["case"] for e in events], cmd[6:])
            for e in events:
                if e["case"] == "chat_short":
                    continue
                same([e["length"], e["forced"], e["run"], e["active_tokens"]],
                     [N, cmd[2] == "forced", cmd[1], N+len(e["ids"])-1])
                state = e["final"]
                if i in (9, 12) and e["slot"] == 0:
                    d = e["deferral"]
                    same([d["before"], d["callbacks"]], [d["after"], 0])
                    check("0" not in d["retained"] and "0" not in state, "release")
                    state = d["before"]
                same(state[str(e["slot"])], dict(active_tokens=e["active_tokens"],cache_sha256=e["cache_sha256"]))
                ledger.add(e["prompt_sha256"], e["case"], arm, e["ids"], study,
                           natural=not e["forced"], state=e["cache_sha256"], solo=i < 6)
    p, rep, get = archive(root, CAP)
    for i in (0,1,2,3,5,6,7,8,9):
        row = get(f"{i:02}.json")["row"]
        for t in row["turns"]:
            if t["role"] == "chat":
                continue
            if t["status"] == "deferred":
                check((i, t["role"]) in ((8,"b"),(9,"replace-a")) and not t["ids"], "deferral")
                continue
            role = t["role"]
            edited = i in (2,3,8,9)
            case = p["fixtures"][role + str(int(edited))]
            same([t["length"], t["limit"], t["status"], t["prompt_sha256"]], [N,64,"served",case["prompt_sha256"]])
            name = "baseline" if role == "seed" else ("edited_" if edited else "") + "agent_" + role
            gold = dict(zip(case["field_names"], case["expected"], strict=True))
            z = ledger.add(t["prompt_sha256"], name, G, t["ids"], CAP, anchor=gold if i<4 else None,
                           state=t["usage"]["cache_sha256"], solo=i < 4)
            if i < 4:
                old = rep["fresh_agent_quality"][row["action"]][role]
                same([z["fields"], z["strict"], z["stopped"]], [old["correct"], old["exact"], old["stopped"]])


def totals(grades):
    failed = [z for z in grades if z["status"] != "exact"]
    all_slots = [(z["fields"][k], z["raw"][k], z["present"][k]) for z in grades for k in z["fields"]]
    return dict(demands=len(grades), exact=sum(z["strict"] for z in grades),
                exact_stopped=len(grades)-len(failed), stopped=sum(z["stopped"] for z in grades),
                slots=len(all_slots), official=sum(t[0] for t in all_slots),
                raw=sum(t[1] for t in all_slots), anywhere=sum(t[2] for t in all_slots),
                lost_position=dict(filtered=sum(not a and b for a, b, c in all_slots),
                                   elsewhere=sum(not a and not b and c for a, b, c in all_slots),
                                   absent=sum(not a and not c for a, b, c in all_slots)),
                failures=dict(Counter(z["status"] for z in failed)),
                shorter_than_requested=sum(z["missing_slot"] for z in failed),
                final_code_in_failures=dict(Counter(z["final"] for z in failed)))


def _contrast(root):
    """Separate scored diagnostics help select the next contrast. They add no demands."""
    for study, pin, diff in (
        ("early-02", "f62d726ce045dab0722a20da2daeb26d0d3b54bc90beac1a65ac506b54900778", None),
        ("tailv-01", "d3af218dfdbfcb10c9446bb9258b5e962987da28139fae14f7cffd4e64efcd7e", 63),
    ):
        doc = read(root / study / "verified.json", pin)
        triplet, = doc["triplets"]
        c = triplet["comparison"]
        same([doc["complete"], triplet["accepted"], c["case"], c["candidate_checked"],
              c["first_difference"], c["candidate_stop_index"]], [False, False, "sham", True, diff, 48])
    d = read(root / "digit-01/verified.json",
             "bfec8b873a963b3f7459c0f5ee068b81fbf4c7f41c85350bfcdf2d596fd7bfea")["contrast"]
    same([d["first_difference"], d["lost"], d["gained"], d["common_history_at_48"]],
         [43, ["Birch"], ["Elm"], False])
    return dict(sham_final_key_first_change=None, sham_final_value_first_change=63,
                sham_stop=48, original_value_width_first_change=43, equal_history_at_48=False)


def review(root=BANK):
    root = Path(root).resolve(strict=True)
    data = gather(root)
    same(sha(compact({p: [x["name"], list(x["gold"].items())] for p, x in data.cases.items()})), RUBRICS)
    all_cases = list(data.cases.values())
    paired = [x for x in all_cases if set(x["arms"]) == {G, K}]
    check(len(all_cases) == len(set(x["name"] for x in all_cases)) == 12
          and len(paired) == 10 and {x["name"] for x in all_cases if K not in x["arms"]}
          == {"edited_agent_a", "edited_agent_b"}, "question coverage")
    summary = lambda xs: {a: totals([x["arms"][a][1] for x in xs if a in x["arms"]]) for a in (G, K)}
    groups, failures = {k: [] for k in ("retained", "gain", "loss", "missed_both")}, []
    for x in paired:
        a, b = [x["arms"][key][1]["status"] == "exact" for key in (G, K)]
        group = "retained" if a and b else "missed_both" if not (a or b) else "gain" if b else "loss"
        groups[group].append(x["name"])
    forced = natural = 0
    for prompt, x in data.cases.items():
        for arm, (_, grade, counts) in x["arms"].items():
            f = sum(n for (_, nat), n in counts.items() if not nat)
            t = counts.total() - f
            forced += f
            natural += t
            if grade["status"] == "exact":
                continue
            failures.append(dict(name=x["name"], prompt_sha256=prompt, profile=arm,
                                 sources=sorted({k for k, _ in counts}), forced=f, natural=t,
                                 slots=len(x["gold"]), official=sum(grade["fields"].values()),
                                 raw=sum(grade["raw"].values()), anywhere=sum(grade["present"].values()),
                                 **{k: grade[k] for k in ("status", "final", "stop_index", "missing_slot",
                                     "first_canonical_difference", "labels", "malformed", "other_literal")}))
    same([forced, natural], [70, 28])
    same(dict(data.coverage), dict(solo_forced=54, service_forced=16, solo_natural=4, service_natural=24))
    return dict(schema=1, scope="32K public development controls", dedup="prompt_file_sha256",
                forced_replies=forced, natural_replies=natural, sources=dict(data.sources), coverage=dict(data.coverage),
                unique_demands=len(all_cases), affected_demands=len({x["prompt_sha256"] for x in failures}),
                paired=summary(paired), paired_outcomes=groups, observed=summary(all_cases),
                failures=failures, excluded=["assisted", "supplied_history", "deferred", "aborted", "short"],
                diagnostic_context=_contrast(root), release_qualified=False)


if __name__ == "__main__":
    print(json.dumps(review(), sort_keys=True, indent=2))
