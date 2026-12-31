"""Offline order effects and exact thresholds from the sealed M5 Pro AC-02 panel."""
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2] / "Review"
PANEL = ROOT / "docs/prefill/project-cycle2/evidence/ac-02"
INDEX = "707b523d0452a67d4f7ccab635e695c47973cba2a57dca1d0a6f7ec0ee94bc0b"
PLAN = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
CHECK = "78cb2bc27ce3fbefcfacff5ed04b55594236f05dfcdcdfb3f1b35b8f2ff03dcc"
ARMS = ("original", "current")
TASKS = ("dictionary", "logbook")
NS = 10**9


def require(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(f, expected):
    require(f.resolve(strict=True) == f and f.is_file(), "path")
    raw = f.read_bytes()
    require(sha256(raw).hexdigest() == expected, "digest")
    return raw


def panel():
    """Reproduce the published verifier first. Read only AC-02 and its public dependencies."""
    index = json.loads(pinned(PANEL / "index.json", INDEX))
    require(index["study"]["pin"] == PLAN and index["study"]["stopped"] is False, "study")
    verifier = ROOT / "Research/ProjectAC/controls.py"
    pinned(verifier, CHECK)
    ac = runpy.run_path(str(verifier))
    verified = ac["replay"](PANEL / "data/records", PLAN)
    reference = json.loads(pinned(PANEL / "verified.json", index["report_sha256"]))
    require(verified == reference, "replay")
    def read(label):
        key = "records/" + label + ".json"
        data = pinned(PANEL / "data" / key, index["files"][key])
        return json.loads(data, parse_float=Decimal)
    schedule = read("plan")["schedule"]
    require(len(set(schedule)) == len(schedule) == 20, "schedule")
    return {name: read(name)["row"] for name in schedule}


def ns(seconds):
    value = Fraction(seconds) * NS
    require(value > 0 and value.denominator == 1, "clock precision")
    return int(value)


def display(number):
    with localcontext() as c:
        c.prec = 24
        ratio = Fraction(number)
        return format(Decimal(ratio.numerator) / Decimal(ratio.denominator), "f")


def reduction(before, after):
    return display(100 * (1 - Fraction(after, before)))


def timing_only(original_ns, trial_ns):
    """Two integer sums for equal panels at one length. No quality or launch authority."""
    require(all(type(k) is int and k > 0 for k in (original_ns, trial_ns)), "invalid time")
    return {str(cut): 100 * trial_ns <= (100 - cut) * original_ns for cut in (30, 60)}


def ordered_pairs(records, n):
    require(type(n) is int and n in (8192, 32704), "length")
    groups = {key: [] for key in ARMS}
    answers = {}
    peaks = {key: [] for key in ARMS}
    clocks = {key: [] for key in ARMS}
    observed = [(name.split("-"), row) for name, row in records.items()
                if name.split("-")[2] == str(n) and not name.startswith("audit-")]
    require(len(observed) == 8, "panel size")
    for j in range(0, 8, 2):
        ((left, a), (right, b)) = observed[j:j+2]
        task, start, _, rep = left
        require(task in TASKS and rep in ("1", "2") and right[0] == task
                and right[3] == rep and {start, right[1]} == set(ARMS), "crossed pair")
        by_arm = {start: a, right[1]: b}
        for role, row in by_arm.items():
            require(row["document"] == task and row["n"] == n and row["completed"] is True
                    and type(row["correct_positions"]) is int and 0 <= row["correct_positions"] <= 8
                    and row["exact_answer"] is (row["correct_positions"] == 8)
                    and row["arm"] == ("reference" if role == "current" else "original")
                    and row["reused_tokens"] == row["swapouts_pages"] == 0
                    and len(row["token_ids"]) == 64 and 0 < row["peak_gib"] < 12, "control")
            outcome = (row["prompt_sha256"], row["token_ids"], row["correct_positions"], row["exact_answer"])
            require(answers.setdefault(task, outcome) == outcome, "inconsistent answer")
            peaks[role].append(row["peak_gib"])
            clocks[role].append(ns(row["ttft_s"]))
        groups[start].append((task, clocks["original"][-1], clocks["current"][-1]))
    require(all(sorted(t for t, _, _ in rows) == list(TASKS) for rows in groups.values()), "order balance")
    return groups, answers, peaks, clocks


def report(records, n):
    groups, answers, peaks, times = ordered_pairs(records, n)
    old, new = (sum(times[k]) for k in ARMS)
    order = {}
    for first, rows in groups.items():
        before = sum(x for _, x, _ in rows)
        after = sum(y for _, _, y in rows)
        order[first + "_first"] = dict(pairs=len(rows), wins=sum(y < x for _, x, y in rows),
                                       reduction_pct=reduction(before, after))
    routes = {}
    for k in ARMS:
        runs = times[k]
        routes[k] = dict(mean_s=display(Fraction(sum(runs), len(runs)*NS)),
                         range_ns=[min(runs), max(runs)], sampled_peak_gib=display(max(peaks[k])))
    targets = {}
    for cut in (30, 60):
        ceiling = Fraction(old*(100-cut), 100)
        targets[str(cut)] = dict(ceiling_s=display(ceiling/(4*NS)),
                                 further_cut_s=display((new-ceiling)/(4*NS)),
                                 further_cut_pct=reduction(new, ceiling))
    return dict(routes=routes, orders=order, matched_pairs=4, unique_tasks=len(answers),
                exact_tasks=sum(a[-1] for a in answers.values()),
                correct_fields=sum(a[-2] for a in answers.values()), fields=16,
                fixed_predictions_per_run=64, natural_completion_rate=None,
                reduction_pct=reduction(old, new), targets=targets,
                timing_only=timing_only(old, new), promotion=False)


def main():
    records = panel()
    return {str(n): report(records, n) for n in (8192, 32704)}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
