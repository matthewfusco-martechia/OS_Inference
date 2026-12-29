"""Offline subset audit. Accept only published K32-02 and post-replay diagnostic dictionaries."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2] / "docs/prefill/project-cycle2/evidence/k32-02"
INDEX = "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b"
PLAN = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
EVIDENCE = "ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b"
STOP = (151643, 151645)
SEEDS = {"archive_dictionary": 523649717, "archive_logbook": 523649910}
ROLES = ("first_digit", "later_digit", "separator", "terminal")


def require(value, why):
    if not value:
        raise ValueError(why)


def stamp(ids, newline=False):
    raw = json.dumps(ids, separators=(",", ":")).encode()
    return sha256(raw + (b"\n" if newline else b"")).hexdigest()


def pinned(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, "changed " + path.name)
    return json.loads(raw)


def supplied(name, expected):
    keys = ("early", "middle", "late", "private")
    if name in SEEDS:
        rng = random.Random(SEEDS[name])
        rng.sample(range(100000, 1000000), 8)
        keys = rng.sample(("Alder", "Birch", "Cedar", "Elm", "Hazel", "Maple", "Oak", "Pine"), 8)
    text = " ".join(expected[k] for k in keys)
    return [220 if ch == " " else int(ch) + 15 for ch in text]


def anchors(root=ROOT):
    index = pinned(root / "index.json", INDEX)
    plan = pinned(root / "data/plan.json", PLAN)
    report = pinned(root / "verified.json", index["report_sha256"])
    require((report["plan_sha256"], report["evidence_sha256"]) == (PLAN, EVIDENCE), "prior identity")
    result = {}
    for i in range(10, 18):
        job = plan["jobs"][i]
        name, group = job["name"], job["group"]
        source = report["pairs"][i // 2]
        key, arm = ("control", "g64") if group == 64 else ("candidate", "k32")
        score = source[key]
        target = supplied(name, score["expected"])
        filename = f"{i:02}.result.json"
        digest = index["files"][filename]
        ids = pinned(root / "data" / filename, digest)["token_ids"]
        # The schema intervention registered the original stdout digest.
        # Its redacted export is independently bound to the same attempt.
        prev = index["files"][f"{i - 1:02}.trace.json"]
        attempt, trace = (pinned(root / "data" / entry, index["files"][entry])
                          for entry in (f"{i:02}.attempt.json", f"{i:02}.trace.json"))
        require(attempt == dict(index=i, plan=PLAN, previous=prev), "wrong attempt")
        require(trace["index"] == i and trace["previous_sha256"] == prev and
                trace["command"] == job["command"] and trace["checkpoint_sha256"] == plan["checkpoint"]
                and trace["binary_sha256"] == plan["registered_cli"][str(group)], "wrong trace")
        raw_digest = trace["result_sha256"]
        require(type(raw_digest) is str and len(raw_digest) == 64 and
                all(ch in "0123456789abcdef" for ch in raw_digest), "bad result identity")
        require(source["name"] == name and stamp(ids) == score["predictions_sha256"], "original stream")
        wrong = next((j for j, t in enumerate(target) if ids[j] != t), None)
        if wrong is None and ids[len(target)] not in STOP:
            wrong = len(target)
        # The first wrong choice still has an unmodified preceding history.
        required = 1 + (len(target) if wrong is None else wrong)
        result[name, arm] = dict(index=i, target=target, required=required, ids=ids, digest=digest,
                                 raw_digest=raw_digest,
                                 prompt=job["prompt_file_sha256"], correct=score["correct_positions"])
    return result, dict(plan=PLAN, evidence=EVIDENCE, rows_bound=18, executables=plan["registered_cli"])


def check_report(report, parent, matched):
    require(report["prior"] == dict(parent, rows_replayed=18 if matched else [8, 9, 12, 13]),
            "different prior")
    require(report["complete"] is True and report["partial"] is False and report["failures"] == [] and
            report["release_qualified"] is False and len(report["rows"]) == report["processes"] == 8 and
            len(report["pairs"]) == 4 and all(r["failures"] == [] for r in report["rows"]),
            "incomplete or rejected study")


def check_matched(rows, base):
    proposals = {}
    for i, row in enumerate(rows):
        key = row["case"], row["arm"]
        a = base[key]
        n, required, ids = len(a["target"]), a["required"], row["proposals"]
        require(row["index"] == i and row["prior_index"] == a["index"] == 10 + (i ^ 1)
                and row["history_sha256"] == stamp(a["target"], True) and row["prompt_sha256"] == a["prompt"]
                and row["supplied_count"] == n and row["prior_ids_required"] == required,
                "wrong matched registration or cutoff")
        require(isinstance(ids, list) and len(ids) == n + 1 and all(type(t) is int and 0 <= t < 151936 for t in ids)
                and ids[:required] == a["ids"][:required], "different unassisted choice")
        proposals[key] = ids
    return proposals


def partition(base, proposals=None):
    groups = {}
    for name in (*SEEDS, "agent_a", "chat"):
        g, k = base[name, "g64"], base[name, "k32"]
        target = g["target"]
        require(target == k["target"] and g["prompt"] == k["prompt"], "unpaired request")
        for j in range(len(target) + 1):
            changed = [arm for arm, a in (("g64", g), ("k32", k)) if j >= a["required"]]
            key = "both_changed" if len(changed) == 2 else "only_" + changed[0] + "_changed" if changed else "neither_changed"
            role = "terminal" if j == len(target) else "separator" if j % 7 == 6 else "first_digit" if j % 7 == 0 else "later_digit"
            area = groups.setdefault(key, {r: {"decisions": 0} for r in ROLES})[role]
            area["decisions"] += 1
            if proposals is not None:
                allowed = STOP if role == "terminal" else (target[j],)
                for arm in ("g64", "k32"):
                    correct = arm + "_correct"
                    area[correct] = area.get(correct, 0) + int(proposals[name, arm][j] in allowed)
    return groups


def continuation(a, proposed, ids):
    """Require identical greedy predictions only on identical supplied prefixes."""
    target = a["target"]
    require(a["required"] == 49 and len(target) == 55 and target[48] == 220 and a["ids"][48] in STOP,
            "wrong boundary")
    require(len(ids) == 64 and all(type(x) is int and 0 <= x < 151936 for x in ids) and
            ids[:49] == target[:49] and proposed[:49] == a["ids"][:49], "wrong intervention")
    for i in range(49, 56):
        require(ids[i] == proposed[i], f"same history, different proposal at {i}")
        if i < 55 and ids[i] != target[i]:
            return dict(compared=i - 48, first_wrong=i, terminal_compared=False)
    return dict(compared=7, first_wrong=None if ids[55] in STOP else 55, terminal_compared=True)


def cross_check(a, proposed, schema, ids):
    shadow, on = schema["rows"][4:6]
    prior = dict(index=12, prior_ids=stamp(a["ids"]), result=a["raw_digest"])
    for i, row in enumerate((shadow, on), 4):
        mode = "shadow" if i == 4 else "on"
        event = row["event"]
        require((row["index"], row["case"], row["group"], row["mode"]) == (i, "archive_logbook", "k32", mode)
                and row["prior"] == prior and row["input_sha256"] == a["prompt"], "wrong schema registration")
        require(event["raw_id"] == a["ids"][48] and event["selected_id"] == (220 if i == 5 else a["ids"][48])
                and event["eligible"] is True and event["replaced"] is (i == 5), "wrong stop or replacement")
        require(row["unassisted"]["ids_sha256"] == prior["prior_ids"] and row["unassisted"]["correct"] == a["correct"] == 7
                and row["observed"]["ids_sha256"] == stamp(ids if i == 5 else a["ids"]), "changed free reply or on stream")
    result = continuation(a, proposed, ids)
    pair = schema["pairs"][2]
    require((pair["case"], pair["group"]) == ("archive_logbook", "k32") and pair["verified"] is True
            and pair["recovered_last_field"] is True and pair["intervened"] is True and pair["exact_gain"] is True
            and result["first_wrong"] is None and on["observed"]["exact"] is True
            and (pair["unassisted_correct"], pair["structured_correct"]) == (7, 8), "unverified structured completion")
    return result


def review(root=ROOT, *, matched=None, schema=None, schema_on_ids=None):
    """Use only trusted post-replay dictionaries. No diagnostic files discovered or opened."""
    base, parent = anchors(root)
    require((schema is None) == (schema_on_ids is None) and (matched is not None or schema is None),
            "unlinked schema")
    proposals = None
    if matched is not None:
        check_report(matched, parent, True)
        require(matched["conditional_only"] is True, "wrong study")
        proposals = check_matched(matched["rows"], base)
    result = dict(partition=partition(base, proposals), matched_checked=matched is not None,
                  continuation=None, changes_unassisted_score=False)
    if schema is not None:
        check_report(schema, parent, False)
        require(schema["unassisted_scores_changed"] is False and schema["eligible_for_unseen"] is False, "scope")
        key = "archive_logbook", "k32"
        result["continuation"] = cross_check(base[key], proposals[key], schema, schema_on_ids)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("published_k32", nargs="?", type=Path, default=ROOT)
    print(json.dumps(review(parser.parse_args().published_k32), indent=2))
