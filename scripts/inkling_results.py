"""Verify the timed Inkling trials against the token archive before reporting speed."""

import argparse
import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling_compare import check, fingerprint, score
from inkling_kernels import validate_rows
from inkling_profiles import variant


def summarize(path, suite, reference):
    data = json.loads((path / "report.json").read_text())
    check(not data["audit"] and data["runs"], "need a timed trial")
    if "planned" in data:
        check(data["planned"] == [run["key"] for run in data["runs"]], "missing planned trials")
    check(data["suite"] == fingerprint(suite), "suite changed")
    check(data["reference"] == fingerprint(reference), "reference changed")
    cases = json.loads(suite.read_text())
    ref = {r["name"]: r["tokens"] for r in map(json.loads, reference.read_text().splitlines())}
    groups = collections.defaultdict(list)
    responses = collections.defaultdict(list)
    capped = set()
    for i, run in enumerate(data["runs"]):
        key = run["key"]
        check(run["options"] == variant(key), "unexpected options")
        log = path / f"{i}-{key}.jsonl"
        rows = [json.loads(s) for s in log.read_text().splitlines() if s.startswith("{")]
        validate_rows(cases, rows, ref, key)
        actual = score(rows[1:])
        check(all(run[k] == v for k, v in actual.items()), "inconsistent timing record")
        capped.update(r["name"] for r in rows[1:] if r["tokens"][-1] != 200006)
        groups[key].append(run)
        responses[key].extend(rows[1:])
    check(len(list(path.glob("*.jsonl"))) == len(data["runs"]), "incomplete trial")
    tokens = [ref[t["name"]][: t["limit"]] for t in cases[1:]]
    result = dict(
        reference_tokens=sum(map(len, tokens)),
        cases=len(tokens),
        capped=sorted(capped),
        token_sha256=hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
        profiles={},
    )
    for key, group in groups.items():
        speeds = [r["decode_tps"] for r in group]
        totals = [r["seconds"] for r in group]
        per_request = [
            (len(row["tokens"]) - 1) / (row["seconds"] - row["first"])
            for row in responses[key]
            if len(row["tokens"]) > 1
        ]
        result["profiles"][key] = dict(
            runs=len(group),
            min_tps=min(speeds),
            max_tps=max(speeds),
            median_tps=statistics.median(speeds),
            runs_at_75=sum(x >= 75 for x in speeds),
            runs_at_90=sum(x >= 90 for x in speeds),
            timed_requests=len(per_request),
            requests_at_90=sum(x >= 90 for x in per_request),
            min_request_tps=min(per_request, default=None),
            max_request_tps=max(per_request, default=None),
            mean_suite_s=statistics.mean(totals),
            median_suite_s=statistics.median(totals),
            swapout_bytes=sum(r["swapout_bytes"] for r in group),
            pooled=score(responses[key]),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.path, args.suite, args.reference), indent=2))
