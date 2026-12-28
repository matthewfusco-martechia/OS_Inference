"""Read-only replay of the excluded 8K screen through index 34. No timing selection."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
COMBINED = HERE.parent / "ProjectCombinedCheck"
PLAN = "d10e79eb1081fb2f3e656e944deaf64ff4a2002d1a0fd140c5d265d39d485559"
# SHA-256 over the original collector's encoding of {sanitized filename: file SHA-256}.
PREFIX = "18eb3a3b9b5745dd6bc102240f07166435424bc0ae8d11dfe876c417988ebd36"
COUNT = 35
PLANNED = 42
SCRIPTS = {
    "study.py": "48b464c96063e429731c8d1158c402f9bd7f183ff5174d2d5a08300ffe00cb8d",
    "audit.py": "c6793134b02d48e3377b7e8ed0cf9290a2734d0d47c1ed10e648cea10f47376c",
    "design.py": "36709506a92478426dd73fd4d3c3e444f8e18fca4ef56cee67b39be9563fc9bd",
    "../ProjectStopCheck/stop.py": "e52b1a9d0de6cc1e19d8bcff78389ee255665ea2a7fdcec05ae277009df7a9dd",
}
for name, expected in SCRIPTS.items():
    path = COMBINED / name
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("changed replay dependency: " + name)

STUDY = runpy.run_path(str(COMBINED / "study.py"))
read, encode, digest, check = (STUDY[k] for k in ("read", "encode", "digest", "check"))
STARTS = {f"{i:02}.started" for i in range(COUNT+1)}
NAMES = STARTS | {"plan.json"} | {f"{i:02}.json" for i in range(COUNT)}


def review(folder, pin, tokenizer):
    """Return exclusion details for the single sanitized attempt, without decoding stderr."""
    root = Path(folder)
    check(pin == PLAN, "different screen registration")
    check(root.is_dir() and root.resolve(strict=True) == root.absolute() and
          {f.name for f in root.iterdir()} == NAMES, "expected sanitized 00–34 and final 35.started only")
    expected = (pin + "\n").encode()
    stamps = {}
    for name in STARTS:
        marker = read(root, name)
        check(marker == expected, "unbound start marker")
        stamps[name] = digest(marker)
    read(root, "plan.json", pin)
    ctx = STUDY["S"]["context"](STUDY["ROOT"], Path(tokenizer))
    plan = STUDY["load"](root, pin, ctx)
    check(plan["n"] == 8192 and plan["profile"] == "screen" and len(plan["commands"]) == PLANNED,
          "different schedule")
    rows = STUDY["P"]["records"](root, ctx[0], COUNT)
    # load and records require canonical bytes. Bind the exact parsed objects
    # being audited, including every observation, to this interrupted prefix.
    stamps["plan.json"] = digest(encode(plan))
    stamps.update({f"{i:02}.json": digest(encode(row)) for i, row in enumerate(rows)})
    check(digest(encode(stamps)) == PREFIX, "different completed observations")
    report = STUDY["analyze"](ctx, plan, pin, rows)
    check(report["verified"] == COUNT and report["complete"] is False and report["summary"] == {},
          "unexpected qualification or partial comparison")
    runs = report["runs"]
    loaded = [r for r in runs if r["loaded"]]
    answers = [task["score"] for run in runs for task in run["tasks"].values()]
    check(len(answers) == report["cache_audits"] and len(loaded) == 25, "work coverage")
    gaps = []
    for index, (a, b) in enumerate(zip(rows, rows[1:]), 1):
        pages = b["swap_before"] - a["swap_after"]
        check(pages >= 0, "system swap counter decreased")
        if pages:
            gaps.append(dict(before_index=index, pages=pages))
    return dict(planned=PLANNED, verified=COUNT, started_without_result_index=COUNT, never_started=PLANNED-COUNT-1,
                complete=False, eligible=False, release_qualified=False, p95_established=False,
                predictions=report["predictions"], states=report["cache_audits"],
                controls=COUNT-len(loaded), loaded=len(loaded),
                matched_predictions=report["matched_predictions"],
                matched_active_caches=report["matched_active_caches"],
                exact_answers=sum(x["exact"] for x in answers),
                exact_loaded_chats=sum(r["ticket_ok"] for r in loaded),
                missing_visible=sum(not x["visible"] for x in answers),
                foreign_outputs=sum(bool(x["foreign_anywhere"] or x["foreign_visible"]) for x in answers),
                deferred=sum(r["deferred"] for r in loaded),
                missed_polls=sum(r["missed_polls"] for r in runs),
                max_required_kv_bytes=max(r["required"] for r in runs),
                max_sampled_resident_bytes=max(r["sampled_peak_bytes"] for r in runs),
                sampled_resident_violations=sum(not r["sampled_below_12_gib"] for r in runs),
                completed_swapouts_pages=sum(r["swapouts"] for r in runs),
                between_process_swapouts=gaps)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(**vars(args)), sort_keys=True, allow_nan=False))
