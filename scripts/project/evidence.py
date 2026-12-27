"""Freeze approved synthetic traces or verify a sealed research bundle.

Only registered plans, result rows and the monitored counters needed for
replay travel. Never copy model files, KV, project prompts, keys, log files,
terminal output, stderr, machine identifiers or arbitrary directory contents.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import runpy
import tempfile

chat = runpy.run_path(str(Path(__file__).with_name("chat.py")))
classic = chat["classic"]
check, parse, compact = (classic[k] for k in ("check", "parse", "compact"))
TRACE = set("attempted binary_sha256 command elapsed_s missed power_end power_start sampled_peak_bytes "
            "samples swapouts wall_s".split())


def encode(o):
    return (json.dumps(o, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def file_record(root, name, pin):
    p = Path(name)
    check(len(p.parts) == 2 and re.fullmatch(r"(8192|32704)-[a-z-]+", p.parent.name),
          "unexpected phase")
    trace = re.fullmatch(re.escape(p.parent.name)+r"-[0-9]{2}\.trace\.json", p.name)
    check(p.name in ("results.jsonl", "plan.json") or trace, "unexpected record")
    src = root / p
    check(not src.is_symlink() and not src.parent.is_symlink() and src.is_file(), "unexpected link")
    data = src.read_bytes()
    check(sha256(data).hexdigest() == pin, "changed " + name)
    if trace:
        check(set(parse(data)) == TRACE, "additional monitor fields")
    check(not re.search(rb"/(?:Users|home|private|var)/|-----BEGIN |AKIA[A-Z0-9]{16}", data),
          "possible personal path or credential")
    return data


def replay(source, names, tokenizer, expected):
    check(len(names) == len(set(names)), "duplicate phase")
    paths = []
    for name in names:
        check(re.fullmatch(r"(8192|32704)-[a-z-]+", name) and not (source / name).is_symlink(), "phase name")
        paths.append(source / name)
    screens = {}
    core = [p for p in paths if "-chat-" not in p.name]
    screens["project"] = classic["report"](core, tokenizer, expected.get("project"))
    for size in (8192, 32704):
        group = [p for p in paths if p.name.startswith(f"{size}-chat-")]
        if group:
            key = f"chat-{size}"
            check(f"{size}-controls" in names, "chat must include its own fresh controls")
            screens[key] = chat["replay"](group, source / f"{size}-controls", tokenizer, expected.get(key))
    check(not expected or set(expected) == set(screens), "wrong report set")
    check(len({r["binary_sha256"] for r in screens.values()}) == 1, "cannot mix probe builds")
    check(all(r["status"] != "failed" and not r["release_qualified"] for r in screens.values()),
          "invalid diagnostic")
    files = {}
    for result in screens.values():
        for path, pin in result["files"].items():
            check(files.setdefault(path, pin) == pin, "conflicting evidence")
    check({Path(k).parent.name for k in files} == set(names), "unregistered phase")
    return screens, files


def seal(source, target, names, tokenizer, revision):
    check(not target.exists() and re.fullmatch(r"[a-f0-9]{40}", revision), "expected new folder and commit")
    screens, files = replay(source, sorted(names), tokenizer, {})
    manifest = dict(schema=1, source_revision=revision, phases=sorted(names),
                    reports={k:r["evidence_sha256"] for k,r in screens.items()},
                    summary_sha256={k:sha256(encode(r)).hexdigest() for k,r in screens.items()})
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        bundle = Path(tmp)/"bundle"
        bundle.mkdir(mode=0o700)
        for name, pin in files.items():
            dst = bundle/name
            dst.parent.mkdir(mode=0o700, exist_ok=True)
            dst.write_bytes(file_record(source, name, pin))
        for key, result in screens.items():
            (bundle/(key+".json")).write_bytes(encode(result))
        (bundle/"registry.json").write_bytes(encode(manifest))
        pin = sha256(encode(manifest)).hexdigest()
        verify(bundle, tokenizer, pin)
        bundle.rename(target)
    return pin


def verify(bundle, tokenizer, pin):
    raw = (bundle/"registry.json").read_bytes()
    check(sha256(raw).hexdigest() == pin, "wrong registry")
    registry = parse(raw)
    check(registry["schema"] == 1 and re.fullmatch(r"[0-9a-f]{40}", registry["source_revision"]), "schema")
    screens, files = replay(bundle, registry["phases"], tokenizer, registry["reports"])
    required = set(files) | {"registry.json"} | {k+".json" for k in screens}
    found = set()
    for p in bundle.rglob("*"):
        check(not p.is_symlink(), "symbolic link in bundle")
        if not p.is_dir():
            found.add(str(p.relative_to(bundle)))
    check(found == required, "missing or extraneous evidence files")
    for name, digest in files.items():
        file_record(bundle, name, digest)
    for k, r in screens.items():
        check(encode(r) == (bundle/(k+".json")).read_bytes() and
              sha256(encode(r)).hexdigest() == registry["summary_sha256"][k], "summary disagrees")
    return {k:v["status"] for k,v in screens.items()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", required=True, type=Path)
    mode = p.add_subparsers(dest="mode", required=True)
    create = mode.add_parser("seal")
    create.add_argument("source", type=Path)
    create.add_argument("target", type=Path)
    create.add_argument("--revision", required=True)
    create.add_argument("phases", nargs="+")
    check_only = mode.add_parser("verify")
    check_only.add_argument("target", type=Path)
    check_only.add_argument("--pin", required=True)
    args = p.parse_args()
    os.umask(0o077)
    if args.mode == "seal":
        print(seal(args.source, args.target, args.phases, args.tokenizer, args.revision))
    else:
        print(compact(verify(args.target, args.tokenizer, args.pin)))
