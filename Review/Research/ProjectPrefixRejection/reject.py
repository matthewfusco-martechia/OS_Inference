"""Offline negative evidence for the single stopped b-cross-32704-01 control."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
import traceback


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POLICY = HERE.parent / "ProjectPrefixCheck/check.py"
CHECKER = "462a2092ef6ce71b6497038ce9640adfd23be34ac6ea2b912620a97fdf2a33fe"
BINARY = "789867458a81bd6885562b4a99ac92dc61aeb461006014be8e947b5f050b3d0f"
ORIGINAL = {
    "plan.json": "2b5894b77d443252f7cf566d6991780d256fe17a784099fefb36088cafbdc923",
    "00.started": "f79dcb57d7f0850cfc668341a02490bb1c09344c530698a42d3bcbd742755dfe",
    "00.pending": "1b9a8aff3d3b8cded2978720185c579899888d69a8b73a30d7c4fb905864fe4c",
    "00.stderr": "4c2c826c56558705a7455253343360a6ea706bd7cd36db40a715bf0dee0df1f0",
}
PIN = ORIGINAL["plan.json"]
ARCHIVE = {
    "plan.json": "6120ab4b43726b229ef7679af380514b181243070414b2c74bfdd04deafaea03",
    "00.result.json": "3d94f5adadbecc878eb9c532c6bf57a7b2e5e3a2cdba4a1b14fa7f0893fd9ec6",
}
FAILURE = "unshared B did not answer all four fields"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


EVIDENCE = digest(encode(ARCHIVE))
HEADER = encode(dict(schema=1, kind="prefix-rejection", original_sha256=ORIGINAL,
                     binary_sha256=BINARY, checker_sha256=CHECKER))


def pinned(files, expected):
    check({k: digest(v) for k, v in files.items()} == expected, "unexpected or changed file")
    return files


def read(directory, pins):
    d = directory.absolute()
    check(d.resolve(strict=True) == d and d.is_dir() and {p.name for p in d.iterdir()} == set(pins),
          "expected one stopped attempt only")
    files = {}
    for name in pins:
        f = d / name
        check(not f.is_symlink() and f.is_file() and 0 < f.stat().st_size <= 65536, "unsafe input")
        files[name] = f.read_bytes()
    return pinned(files, pins)


def redact(raw, pin):
    check(pin == PIN, "wrong original registration")
    item = json.loads(pinned(raw, ORIGINAL)["00.pending"])
    ids = item["events"][0].pop("ids")
    result = dict(schema=1, format="extra_active_label", ids_sha256=digest(encode(ids)), capture=item)
    return pinned({"plan.json": HEADER, "00.result.json": encode(result)}, ARCHIVE)


def verify_direct(d, ctx, case, item):
    # Independent bookkeeping for checks the original gate never reached.
    s = d["S"]
    e, = item["events"]
    ids = e["ids"]
    score = s["answer"](ctx, case, ids, False)
    d["privacy"](ctx, ids, case["expected"][-1])
    expected = " ".join(case["expected"])
    check(ctx[1].decode(ids, skip_special_tokens=True) == "ACTIVE\n\n" + expected
          and score["stopped"] and score["visible"] and not score["exact"]
          and not score["malformed_runs"] and score["correct"] == dict.fromkeys(
              ("early", "middle", "late", "private"), True), "different answer failure")
    ledger, size = s["ledger"](s["cases"](ctx, 32704), s["NATURAL"], "agent_b")
    t, cache = e["token_times_ns"], e["cache_sha256"]
    check(d["L"]["H"]["receipt"](cache) and len(t) == len(ids) == 30 and e["peak_mlx_bytes"] > 0,
          "missing delivery or state")
    native = d["V"]["pilot"]()
    native["timeline"](*t, strict=True)
    native["timeline"](e["clock_ns"], e["begin_ns"], *t, e["end_ns"], e["audited_ns"], item["ack_ns"])
    native["timeline"](t[0], e["visible_ns"], e["end_ns"])
    check(t[0] > e["begin_ns"], "empty direct read")
    state = dict(active_tokens=32704 + len(ids) - 1, cache_sha256=cache)
    fields = dict(schema=1, run="bcheck-0-00", n=32704, mode="direct", slot=1, owner_denied=True,
                  prompt_sha256=case["sha256"], reused=0, shared=0, limit=64, admission=ledger,
                  allocated_bytes=size, first_ns=t[0], last_ns=t[-1], final={"1": state}, **state)
    native["exact"]({k: e[k] for k in fields}, fields, "invalid direct control")
    trace = item["trace"]
    check(not trace["missed"] and 0 < trace["sampled_peak_bytes"] < 12 << 30, "unhealthy control")
    return score


def verify(files, pin, evidence, tokenizer):
    check(pin == ARCHIVE["plan.json"] and evidence == EVIDENCE, "wrong rejection receipt")
    result = json.loads(pinned(files, ARCHIVE)["00.result.json"])
    check(files["plan.json"] == HEADER and not POLICY.is_symlink() and digest(POLICY.read_bytes()) == CHECKER,
          "changed policy or manifest")
    d = runpy.run_path(str(POLICY))
    ctx = d["S"]["context"](ROOT, tokenizer)
    study = d["Study"](ctx, d["Check"])
    plan = study.plan(BINARY, 32704, "cross")
    case = plan["suffixes"][0]
    item = result["capture"]
    # Only one preimage is allowed. Require both the ID digest and the exact original
    # pending bytes before any scoring. Never trim the label or rescore a shorter answer.
    text = "ACTIVE\n\n" + " ".join(case["expected"])
    ids = ctx[1].encode(text, add_special_tokens=False).ids + [151645]
    check(result["ids_sha256"] == digest(encode(ids)), "changed emitted IDs")
    item["events"][0]["ids"] = ids
    pinned({"plan.json": encode(plan), "00.started": (PIN + "\n").encode(),
            "00.pending": encode(item), "00.stderr": d["Check"].marker + encode(item["marker"])}, ORIGINAL)
    try:
        study.summarize(plan, PIN, [item])
    except ValueError as exc:
        frames = traceback.extract_tb(exc.__traceback__)
        check(exc.args == (FAILURE,) and any(Path(f.filename) == POLICY and f.name == "direct"
              and f.lineno == 82 for f in frames), "wrong rejection")
    else:
        raise ValueError("original checker did not reject")
    score = verify_direct(d, ctx, case, item)
    trace = item["trace"]
    return dict(schema=1, study="prefix-rejection", pin=pin, evidence_sha256=evidence,
                original_pin=PIN, original_sha256=ORIGINAL, original_study=plan["study"], run=item["marker"]["run"],
                revision=plan["revision"], binary_sha256=BINARY, n=32704, index=0, arm="direct", route="unshared",
                attempted=1, scheduled=len(plan["commands"]), accepted=0, audits=0, timed=0,
                scores={"agent_b": score}, issue="Extra ACTIVE label and blank line before four correct numbers.",
                predictions=len(ids), active_tokens=item["events"][0]["active_tokens"], reused=0, shared=0,
                samples=len(trace["samples"]), sampled_peak_bytes=trace["sampled_peak_bytes"],
                missed_polls=len(trace["missed"]), swapouts=trace["swapouts"], failures=[FAILURE],
                stopped=True, complete=False, advance=False, release_qualified=False)


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("raw", type=Path)
    replay = sub.add_parser("replay")
    replay.add_argument("--evidence", required=True)
    replay.add_argument("--partial", required=True, action="store_true")
    for parser in (export, replay):
        parser.add_argument("out", type=Path)
        parser.add_argument("--tokenizer", type=Path, required=True)
        parser.add_argument("--pin", required=True)
    args = p.parse_args()
    if args.command == "export":
        files = redact(read(args.raw, ORIGINAL), args.pin)
        check(args.out.resolve() == args.out.absolute() and args.raw.resolve() not in args.out.resolve().parents,
              "separate new destination required")
        report = verify(files, ARCHIVE["plan.json"], EVIDENCE, args.tokenizer)
        args.out.mkdir(mode=0o700)
        for name, data in files.items():
            with (args.out / name).open("xb") as f:
                f.write(data)
        check(read(args.out, ARCHIVE) == files, "archive write failed")
    else:
        report = verify(read(args.out, ARCHIVE), args.pin, args.evidence, args.tokenizer)
    print(encode(report).decode(), end="")


if __name__ == "__main__":
    main()
