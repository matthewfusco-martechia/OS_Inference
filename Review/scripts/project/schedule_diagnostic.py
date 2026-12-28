"""Replay the scheduling archive and explain errors without revising its scores."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
workload = runpy.run_path(str(HERE / "workload.py"))
check = workload["check"]
study = runpy.run_path(str(HERE.parent / "first_read/schedule_report.py"))
context = runpy.run_path(str(HERE.parent / "long_context.py"))
ARCHIVE_PIN = "c88e58645724fca120da3988e3319625b3a10b06896cad4f27f06216a0938bca"


def diagnose(answer, expected, limit_reached):
    """Count every numeric run in sequence, keeping malformed positions."""
    runs = re.findall(r"[0-9]+", answer)
    states = []
    for i, target in enumerate(expected):
        value = runs[i] if i < len(runs) else None
        if value is None:
            kind = "absent"
        elif value == target:
            kind = "correct"
        elif len(value) != 6:
            partial = (limit_reached and i == len(runs)-1 and answer.endswith(value)
                       and target.startswith(value))
            kind = "unfinished_prefix" if partial else "malformed"
        elif value in expected:
            kind = "other_requested_code"
        else:
            kind = "wrong_code"
        states.append(dict(expected=target, observed=value, kind=kind))
    return dict(slots=states, extra_runs=runs[len(expected):], counts=dict(Counter(s["kind"] for s in states)),
                numeric_only=answer.split() == runs, malformed_runs=sum(len(v) != 6 for v in runs),
                correct_anywhere=sum(v in runs for v in expected))


def replay(tok):
    root, runs = study["ROOT"], study["RUNS"]
    raw = (root/"SHA256SUMS").read_bytes()
    check(sha256(raw).hexdigest() == ARCHIVE_PIN, "changed scheduling registry")
    lines = raw.decode().splitlines()
    for line in lines:
        pin, name = line.split("  ", 1)
        check(sha256((root/name).read_bytes()).hexdigest() == pin, "changed scheduling evidence " + name)
    report = study["report"]()
    check((json.dumps(report, indent=2, allow_nan=False)+"\n").encode() == (runs/"summary.json").read_bytes(),
          "scheduling summary did not reproduce")
    lengths = {}
    for size, stats in report["lengths"].items():
        n, current = int(size), stats["routes"]["current"]
        cases = {}
        for task in ("dictionary", "logbook"):
            name = f"{task}-current-{size}.json"
            row = json.loads((runs/size/name).read_bytes())
            seed = row["seed"]
            prompt, offsets = context["prompt"](tok, n, seed, document=task)
            check(context["compare"]["fingerprint"](prompt) == row["prompt_sha256"], "changed prompt " + name)
            ids = row["token_ids"]
            check(len(ids) == 64 and context["compare"]["fingerprint"](ids) == row["tokens_sha256"],
                  "changed predictions " + name)
            # Invoke the frozen scorer directly, including its strict six-digit filter.
            score = context["score"](tok, ids, seed)
            check(all(row[key] == score[key] for key in ("correct_positions", "exact_answer")),
                  "archived score mismatch " + name)
            _, order = context["records_for_seed"](seed)
            hit_limit = score["answer_tokens"] == len(ids)
            debug = diagnose(score["answer"], score["expected"], hit_limit)
            for slot, location in zip(debug["slots"], order):
                slot.update(station=context["NAMES"][location], record_offset=offsets[location])
            cases[task] = dict(prompt_sha256=row["prompt_sha256"], tokens_sha256=row["tokens_sha256"],
                               answer=score["answer"], benchmark_correct=score["correct_positions"],
                               benchmark_exact=score["exact_answer"], visible_tokens=score["answer_tokens"],
                               output_limit_reached=hit_limit, diagnostic=debug)
        check(sum(r["benchmark_correct"] for r in cases.values()) == current["fields_correct"], "score sum")
        variants = [v for k, v in stats["routes"].items() if k != "current"]
        lengths[size] = dict(power=stats["power"], original_s=stats["original_s"], current_s=current["mean_s"],
                             target_s=stats["target_s"], gap_s=current["mean_s"]-stats["target_s"],
                             current_peak_gib=current["peak_gib"], saved_pct=current["saved_pct"],
                             candidate_wins=sum(v["wins"] for v in variants), comparisons=2*len(variants),
                             candidate_matched_predictions=sum(v["matched_ids"] for v in variants),
                             matching_cache_audits=sum(v["active_cache_matches"] for v in variants),
                             qualified=stats["qualifying"], documents=cases)
    return dict(revision="f00d709", archive_sha256=ARCHIVE_PIN, checked_files=len(lines),
                summary_sha256=sha256((runs/"summary.json").read_bytes()).hexdigest(),
                lengths=lengths, scope="Saved M5 Pro trials. Each document is scored once per length. "
                "A wrong slot or partial code is observable. The records cannot establish what caused it "
                "or what the model would have generated with a larger budget.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(workload["tokenizer"](args.tokenizer)), indent=2, allow_nan=False))
