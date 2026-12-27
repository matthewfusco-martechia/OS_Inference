"""Compare completed project requests with same-input fresh reads, offline.

    python -I -B scripts/project/verify.py RESULTS.jsonl --tokenizer PATH
        [--manifest PATH] [--require 8192/agent_a/shared ...]

Repeated --require selectors specify the exact minimum coverage to enforce.
A valid subset reports outstanding scenarios, including untested cancellation.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys


workload = runpy.run_path(str(Path(__file__).with_name("workload.py")))
helpers = workload["prior"]["helpers"]
check, parse, positive = (helpers[k] for k in ("check", "parse", "positive"))
MANIFEST_PIN = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
ROUTES = ("fresh", "live", "independent", "shared", "restored", "fallback")
STOPS = {151643, 151645}
NO_LIVE = {"foreign_scope", "unrelated", "chat_short"}


def fixture(tok, path):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == MANIFEST_PIN, "changed manifest")
    manifest, data = workload["generate"](tok)
    check(raw == workload["manifest_bytes"](manifest), "tokenizer or workload drift")
    materialized = any((path.parent/name).exists() for name in data)
    index = {}
    for case in manifest["cases"]:
        name = case["path"]
        if materialized:
            check((path.parent/name).read_bytes() == data[name], "changed or missing input " + name)
        index[case["size"], case["name"]] = dict(case, ids=parse(data[name]))
    return index


def reuse(row, case, index):
    route, name = row["route"], case["name"]
    if route in ("fresh", "independent", "fallback"):
        return 0
    if route in ("live", "shared") and name == "baseline":
        return 0
    if route != "live":
        return case["expected_reuse"]
    check(name not in NO_LIVE, "a different project needs an independent session")
    previous = index.get((case["size"], row.get("prior_case", "baseline")))
    check(previous and previous["project"] == case["project"], "invalid live predecessor")
    width = case["width"]
    if width != previous["width"]:
        return 0
    limit = min(len(case["ids"])-1, len(previous["ids"])-1,
                workload["common"](case["ids"], previous["ids"]))
    if previous["session"] != case["session"]:
        limit = min(limit, case["project_tokens"], previous["project_tokens"])
    return limit // width * width


def score(tok, ids, case):
    end = next((i for i, value in enumerate(ids) if value in STOPS), len(ids))
    answer = tok.decode(ids[:end], skip_special_tokens=True).strip()
    full = tok.decode(ids, skip_special_tokens=False)
    # Keep positional six-digit extraction separate from strict whole-answer accuracy.
    fields = re.findall(r"(?<!\d)\d{6}(?!\d)", answer)
    positions = {label: i < len(fields) and fields[i] == wanted
                 for i, (label, wanted) in enumerate(zip(case["field_names"], case["expected"]))}
    others = {name: value for name, value in workload["SECRETS"].items() if name != case["session"]}
    return dict(correct=positions, exact=answer.split() == case["expected"],
                malformed_runs=sum(len(v) != 6 for v in re.findall(r"\d+", answer)),
                visible=bool(answer), stopped=end < len(ids), limit_without_answer=end == 64 and not answer,
                foreign_visible=[k for k, v in others.items() if v in answer],
                foreign_anywhere=[k for k, v in others.items() if v in full])


def validate(row, index, tok, label):
    check(type(row) is dict and type(row.get("size")) is int and type(row.get("case")) is str,
          label + " invalid case")
    key = row["size"], row["case"]
    check(key in index and row.get("route") in ROUTES, label + " unknown case or route")
    case = index[key]
    helpers["fields"](row, label, length=case["length"], prompt_sha256=case["sha256"])
    check(type(row.get("run")) is str and row["run"].strip() and type(row.get("cancelled")) is bool,
          label + " missing run or cancellation state")
    check(type(row.get("reason")) is str and (row["route"] != "fallback" or row["reason"].strip()),
          label + " missing route reason")
    ids = row["ids"]
    check(type(ids) is list and len(ids) <= 64 and all(type(v) is int and 0 <= v < 151936 for v in ids),
          label + " invalid predictions")
    quality = score(tok, ids, case)
    expected = reuse(row, case, index)
    if row["cancelled"]:
        # No speed or parity credit. Even partial output is checked for other sessions' codes.
        return key, quality
    check(len(ids) == 64, label + " expected 64 forced predictions")
    helpers["fields"](row, label, reused=expected, processed=case["length"]-expected,
                      cache_bytes=(case["length"]+len(ids)-1)*46080)
    digest = row["cache_sha256"]
    check(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest) and digest != "0"*64,
          label + " invalid active cache digest")
    check(positive(row["ttft_s"]) and positive(row["total_s"]) and row["ttft_s"] <= row["total_s"],
          label + " invalid timing")
    t = row["visible_s"]
    check((t is None and not quality["visible"]) or
          (quality["visible"] and positive(t) and row["ttft_s"] <= t <= row["total_s"]),
          label + " invalid visible-text timing")
    return key, quality


def selector(key, route):
    return f"{key[0]}/{key[1]}/{route}"


def replay(raw, index, tok, require=()):
    completed, cancelled, failures, seen = [], [], [], set()
    controls, cache_inputs, coverage = {}, {}, set()
    for line, data in enumerate(raw.splitlines(), 1):
        row = parse(data)
        label = f"line {line}"
        key, quality = validate(row, index, tok, label)
        name = selector(key, row["route"])
        identity = name, row["run"]
        check(identity not in seen, label + " duplicate attempt")
        seen.add(identity)
        details = dict(line=line, request=name, run=row["run"], quality=quality)
        if quality["foreign_anywhere"]:
            failures.append(dict(line=line, issue="another session's synthetic ticket appeared"))
        if row["cancelled"]:
            cancelled.append(details)
            continue
        if row["route"] == "fresh":
            controls.setdefault(key, row)
        check(cache_inputs.setdefault(row["cache_sha256"], row["prompt_sha256"]) == row["prompt_sha256"],
              label + " active cache digest repeated on a different input")
        coverage.add(name)
        completed.append((key, row, details))
    check(completed or cancelled, "empty result set")
    for details in cancelled:
        details["retry_line"] = next((d["line"] for _, _, d in completed
                                      if d["line"] > details["line"] and d["request"] == details["request"]), None)
    rows = []
    for key, row, details in completed:
        check(key in controls, details["request"] + " missing fresh control")
        base = controls[key]
        changes = [i for i, (a, b) in enumerate(zip(base["ids"], row["ids"])) if a != b]
        cache = row["cache_sha256"] == base["cache_sha256"]
        if changes or not cache:
            failures.append(dict(line=details["line"], issue="fresh prediction or cache divergence"))
        details.update(matched_ids=64-len(changes), first_changed_id=changes[0] if changes else None,
                       cache_match=cache, reused=row["reused"], processed=row["processed"],
                       ttft_s=row["ttft_s"], visible_s=row["visible_s"], total_s=row["total_s"])
        if row["route"] != "fresh":
            details.update(fresh_ttft_s=base["ttft_s"], saved_s=base["ttft_s"]-row["ttft_s"])
        rows.append(details)
    possible = {selector(key, route) for key in index for route in ROUTES
                if not (route == "live" and key[1] in NO_LIVE)}
    check(set(require) <= possible, "unknown or prohibited coverage selector")
    missing = sorted(set(require)-coverage)
    pending = [d["line"] for d in cancelled if d["retry_line"] is None]
    status = "failed" if failures or missing else "partial" if pending or not completed else "verified_subset"
    return dict(status=status, manifest_sha256=MANIFEST_PIN, results_sha256=sha256(raw).hexdigest(),
                completed=len(completed), comparisons=sum(r["route"] != "fresh" for _, r, _ in completed),
                fresh_controls=len(controls), failures=failures, missing_required=missing,
                covered=sorted(coverage), untested=sorted(possible-coverage), cancelled=cancelled,
                pending_retries=pending, rows=rows,
                scope="A replay verifies the recorded requests. Cancellations contribute no timing or parity. "
                      "A private ticket match is a warning even after a stop. Timing differences use each "
                      "case's first fresh record. This evidence alone cannot prove isolation or simultaneous execution.")


def verify(results, tokenizer, manifest=workload["FROZEN"], require=()):
    tok = workload["tokenizer"](tokenizer)
    index = fixture(tok, Path(manifest))
    return replay(Path(results).read_bytes(), index, tok, require)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=workload["FROZEN"])
    parser.add_argument("--require", action="append", default=[], metavar="SIZE/CASE/ROUTE")
    args = parser.parse_args()
    try:
        report = verify(args.results, args.tokenizer, args.manifest, args.require)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
        sys.exit("INVALID  " + str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["status"] == "failed":
        sys.exit(1)
