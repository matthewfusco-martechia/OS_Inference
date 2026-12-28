"""Replay a sealed three-process diagnostic in an exported archive. Never launch an engine."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
import runpy

P = runpy.run_path(str(Path(__file__).resolve().with_name("probe.py")))
require, digest = P["require"], P["digest"]


def replay(folder, pin, evidence):
    names = {"plan.json", "rows.jsonl", "seal.sha256"}
    require(folder.is_dir() and not folder.is_symlink() and
            {p.name for p in folder.iterdir()} == names, "unexpected follow-up directory")
    for name in names:
        path = folder / name
        require(not path.is_symlink() and path.is_file() and
                0 < path.stat().st_size <= 2**20, "invalid measurement")
    require(all(re.fullmatch("[a-f0-9]{64}", x) for x in (pin, evidence)), "invalid receipt")
    rows = folder / "rows.jsonl"
    require(digest(rows) == evidence and (folder / "seal.sha256").read_bytes() ==
            (evidence + "\n").encode(), "evidence mismatch")
    raw = rows.read_bytes()
    values = list(map(json.loads, raw.splitlines()))
    require(raw == b"".join(P["compact"](r) + b"\n" for r in values), "noncanonical stream")
    previous = 0
    for row in values:
        require(set(row) == {"start", "end", "ac_observations", "result", "index", "pin",
                            "arm", "stable", "binary"} and type(row["index"]) is int and
                type(row["ac_observations"]) is int, "unexpected observation")
        for boundary in ("start", "end"):
            item = row[boundary]
            require(set(item) == {"unix_ns", "monotonic_ns", "power", "swapouts_pages"} and
                    all(type(item[k]) is int for k in item if k != "power") and
                    item["unix_ns"] > previous, "invalid follow-up clock")
            previous = item["unix_ns"]
    result = P["replay"](folder, pin)
    require(digest(rows) == evidence and digest(folder / "plan.json") == pin, "changed replay")
    times = [r["visible_ms"] for r in result["observations"]]
    return dict(result, evidence_sha256=evidence, stock_visible_ms=times[1],
                outer_visible_ms=[times[0], times[2]], original_gate_replaced=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--evidence", required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.folder, args.pin, args.evidence), allow_nan=False, sort_keys=True))
