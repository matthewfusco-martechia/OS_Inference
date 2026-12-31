"""Read only two archived diagnostic runs. Run from the repository root."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path("Review/docs/prefill/project-cycle2")
PLAN = "70e1383f4452f03ea1b3035b4e8b2ffc180761d2f5a9436b0a9172f4a442e02b"
INTERRUPTED = "31d247cd3c8d061574cd6df08a9da45a723cd756fbbd0f0544a58aff217fffdf"
FINISHED = "430b5f5d23c3611645ef6179f3b41f8602157afa9ef3a6478f9fe9f63a15956a"
REPORT = "26c99130ebdf163786e5d279752b4ad837b798d54f521be41635cfe2d1e008cc"
GROUPS = {"g64": 64, "k32": {"key": 32, "value": 64}}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read(path):
    require(path.resolve(strict=True) == path.absolute() and path.is_file()
            and path.stat().st_size < 2**20, "unexpected file")
    return path.read_bytes()


def bundle(folder, count, pin):
    names = {"plan.json"} | {f"{i:02}.{kind}.json" for i in range(count)
                             for kind in ("attempt", "result", "trace")}
    require({p.name for p in folder.iterdir()} == names, "archive membership")
    files = {name: read(folder/name) for name in names}
    hashes = {name: digest(data) for name, data in files.items()}
    require(hashes["plan.json"] == PLAN and digest(compact(hashes) + b"\n") == pin,
            "archive drift")
    return {name: json.loads(data) for name, data in files.items()}


def load():
    completed = ROOT/"evidence/diag-k32-02"
    raw = read(completed/"verified.json")
    require(digest(raw) == REPORT, "report drift")
    return (json.loads(raw), bundle(completed/"data", 32, FINISHED),
            bundle(ROOT/"excluded/diag-k32-01", 25, INTERRUPTED))


def visible(ids):
    require(len(ids) == 64 and all(type(x) is int and x >= 0 for x in ids), "prediction IDs")
    end = next((i for i, x in enumerate(ids) if x in (151643, 151645)), None)
    require(end is not None, "missing stop")
    require(all(15 <= x <= 24 for x in ids[:end]), "non-digit")
    return "".join(str(x - 15) for x in ids[:end]), ids[end]


def stream(data, i, job):
    attempt, trace, result = (data[f"{i:02}.{kind}.json"] for kind in ("attempt", "trace", "result"))
    require(attempt["index"] == trace["index"] == job["index"] == i
            and attempt["plan"] == PLAN and job["n"] == 32704
            and trace["command"] == job["command"]
            and trace["checkpoint_sha256"] == job["checkpoint"], "alignment")
    require(result["kv_group_size"] == GROUPS[job["group"]]
            and result["kv_allocated_bytes"] == job["allocated"]
            and result["reused_tokens"] == 0 and result["prompt_ids"] is None
            and result["text"] is None, "role or reuse")
    return result["token_ids"]


def classify(text, target, rival):
    require(len(text) == len(target) == len(rival) == 6, "digit count")
    return "".join("B" if x == a == b else "T" if x == a else "R" if x == b else "-"
                   for x, a, b in zip(text, target, rival))


def score(report, full, excluded):
    plan = full["plan.json"]
    jobs = plan["jobs"]
    rows = report["rows"]
    require(plan == excluded["plan.json"] and plan["phase"] == report["phase"] == "diagnostic"
            and report["plan_sha256"] == PLAN and report["evidence_sha256"] == FINISHED
            and report["complete"] is True and report["failures"] == report["pending_indices"] == []
            and report["processes"] == len(jobs) == len(rows) == 32 and len(report["pairs"]) == 16,
            "scope")
    # Retain the rejected observation. Do not score it, even for repeatability.
    samples = excluded["24.trace.json"]["samples"]
    times = [0] + [s["seconds"] for s in samples]
    require(len(samples) == 71 and sum(b - a > 1.5 for a, b in zip(times, times[1:])) == 2,
            "exclusion drift")
    answers = {}
    totals = dict.fromkeys(GROUPS, 0)
    repeat = 0
    for i, (job, row) in enumerate(zip(jobs, rows)):
        group = row["group"]
        name = row["details"]["station"]
        target = row["expected"][name]
        cell = row["document"], name, row["position"]
        require(group == job["group"] and job["panel_index"] == i // 2
                and row["name"] == job["name"] == f"reserved_{i//2:02}"
                and row["document"] == i // 8 and row["details"]["position"] == row["position"]
                and row == report["pairs"][i//2]["control" if group == "g64" else "candidate"]
                and (cell, group) not in answers, "row alignment")
        require(job["prompt_file_sha256"] == jobs[i ^ 1]["prompt_file_sha256"]
                and row["expected"] == rows[i ^ 1]["expected"], "pair alignment")
        ids = stream(full, i, job)
        if i < 24:
            require(ids == stream(excluded, i, job), "changed repeat")
            repeat += len(ids)
        require(digest(compact(ids)) == row["predictions_sha256"], "prediction digest")
        text, stop = visible(ids)
        exact = text == target
        require(len(target) == 6 and target.isascii() and target.isdigit()
                and text == row["visible_text"] and len(text) == row["visible_ids"]
                and row["stopped"] is True and stop == row["stop_id"] == 151645
                and row["exact"] is exact and row["correct_positions"] == int(exact), "answer drift")
        answers[cell, group] = (text, target)
        totals[group] += int(exact)
    cells = {(d, s, p) for d in range(4) for s in ("Elm", "Ash") for p in (14050, 18138)}
    require(set(answers) == {(c, g) for c in cells for g in GROUPS}, "coverage")
    for group, n in totals.items():
        official = report["totals"][group]
        require(official["prompts"] == official["fields"] == 16
                and official["correct"] == official["exact"] == n, "denominator or score")
    for d in range(4):
        require(len({target for ((doc, _, _), _), (_, target) in answers.items() if doc == d}) == 1,
                "target changed")
    misses = {g: {c for c in cells if answers[c, g][0] != answers[c, g][1]} for g in GROUPS}
    lost = len(misses["k32"] - misses["g64"])
    recovered = len(misses["g64"] - misses["k32"])
    focus = (1, "Elm", 14050)
    require(totals == {"g64": 12, "k32": 15} and misses["k32"] == {focus}
            and lost == 0 and recovered == 3 and repeat == 1536, "baseline")
    rival, target = answers[focus, "g64"]
    require(rows[13]["details"]["other_station"] == "Maple", "rival annotation")
    positions = {g: classify(answers[focus, g][0], target, rival) for g in GROUPS}
    require(positions == {"g64": "RRRRRR", "k32": "RTTTTT"}, "position drift")
    return dict(documents=4, completed_pairs=16, exact=totals, lost=lost, recovered=recovered,
                repeated_streams=repeat//64, repeated_ids=repeat, extra_scored_pairs=0,
                excluded_index=24, unattempted=7, early_elm_positions=positions)


if __name__ == "__main__":
    print(json.dumps(score(*load()), sort_keys=True))
