"""Supplement the frozen first-read score without modifying any trial or legacy metric.

Usage: python3 -I -B backend_positions.py ARCHIVE > positions.json
Requires a completed independent verification of this archive.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ARMS = ("original", "os", "mlx", "llama")


def fields(answer, expected):
    # Preserve malformed fields. Exact answers still reject trailing text.
    tokens = answer.split()
    return [i < len(tokens) and tokens[i] == value for i, value in enumerate(expected)]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def analyze(folder):
    plan = (folder / "plan.json").read_bytes()
    pin = hashlib.sha256(plan).hexdigest()
    verified = json.loads((folder / "verified.json").read_text())
    require(verified["status"] == "verified" and verified["plan_sha256"] == pin and
            verified["trials"] == 32 and verified["predictions"] == 2048, "Unverified archive")
    schedule = json.loads(plan)["schedule"]
    require(len(schedule) == 32, "Incomplete plan")
    rows, scores, changes = {}, {}, []
    for i, (length, task, seed, arm) in enumerate(schedule):
        r = json.loads((folder / f"{i:02d}.json").read_text())
        key = (length, task, arm)
        require(key not in rows and r["index"] == i and r["plan"] == pin and
                (r["n"], r["task"], r["seed"], r["arm"]) == (length, task, seed, arm),
                "Trial mismatch")
        rows[key] = r
        require((r["answer"].split() == r["expected"]) == r["exact_answer"], "Strict answer mismatch")
        detail = fields(r["answer"], r["expected"])
        scores[key] = sum(detail)
        if scores[key] != r["correct_positions"]:
            changes.append(dict(index=i, n=length, task=task, arm=arm, legacy=r["correct_positions"],
                                positional=scores[key], correct_by_position=detail))
    lengths = {}
    for n in (8192, 32704):
        tasks = ("dictionary", "logbook", "program", "routing")
        control = [rows[n, t, "original"] for t in tasks]
        table = lengths[n] = {}
        for arm in ARMS:
            trials = [rows[n, t, arm] for t in tasks]
            reference = verified["lengths"][str(n)][arm]
            require(all(a["prompt_sha256"] == b["prompt_sha256"] and a["expected"] == b["expected"]
                        for a,b in zip(control,trials)), "Inputs differ")
            require(sum(len(r["expected"]) for r in trials) == 21, "Incorrect field count")
            seconds = mean(r["ttft_s"] for r in trials)
            require(abs(reference["mean_s"] - seconds) < 1e-8 and
                    reference["exact_of_4"] == sum(r["exact_answer"] for r in trials) and
                    reference["correct_of_21"] == sum(r["correct_positions"] for r in trials),
                    "Verified totals changed")
            table[arm] = dict(mean_s=seconds, median_s=median(r["ttft_s"] for r in trials),
                              median_decode_tps=median(r["decode_tps"] for r in trials),
                              sampled_peak_gib=max(r["sampled_gib"] for r in trials),
                              strict_answers_of_4=reference["exact_of_4"],
                              legacy_of_21=reference["correct_of_21"],
                              positional_of_21=sum(scores[n,t,arm] for t in tasks),
                              same_visible_as_original=sum(x["answer"] == y["answer"]
                                                           for x,y in zip(trials,control)),
                              same_predictions_as_original=sum(a == b for x,y in zip(trials,control)
                                                               for a,b in zip(x["token_ids"], y["token_ids"])),
                              first_token_s={r["task"]:r["ttft_s"] for r in trials},
                              win_count=sum(all(r["ttft_s"] < rows[n,r["task"],other]["ttft_s"]
                                                for other in ARMS if arm != other) for r in trials))
        for arm in ARMS:
            table[arm]["original_wait_reduction_pct_vs_arm"] = 100*(1-table["original"]["mean_s"]/table[arm]["mean_s"])
    return dict(device=verified["device"], plan_sha256=pin, lengths=lengths, changes=changes,
                scoring="Whitespace-separated fields in the requested positions. Extra text fails strict match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(analyze(parser.parse_args().archive), indent=2, allow_nan=False))
