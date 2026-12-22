"""Alternate native variants against a frozen checkpoint and exact token fixture."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling_compare import LOCK, ROOT, BINARY, check, fingerprint, model_info, score, sample

from inkling_profiles import environment, variant


def validate_rows(tasks, rows, ref, key):
    check(len(rows) == len(tasks), "missing rows")
    mlx = key == "mlx"
    for t, r in zip(tasks, rows):
        check(
            t["name"] == r["name"] and r["mode"] == ("mlx" if mlx else "oscilla-hybrid"),
            "wrong path",
        )
        tokens = r["tokens"]
        check(tokens and (tokens[-1] == 200006 or len(tokens) == t["limit"]), "incomplete decode")
        steps = min(t["limit"] - 1, len(tokens))
        check(r["nativeBlocks"] == (0 if mlx else 48 * steps), "wrong expert block count")
        check(tokens == ref[r["name"]][: t["limit"]], f"token divergence: {key} {r['name']}")


def verify_features(features, counts, blocks):
    # The pinned model visits 48 layers per decode step. Only passes two
    # and three through its 12-layer core receive message gates.
    steps, partial = divmod(blocks, 48)
    check(steps > 0 and not partial, "invalid audit step count")
    expected = dict(
        compact=24 + 12 * 2,
        join=28 * steps,
        split=48 * steps,
        mix=48 * steps,
        depth=(47 + 48) * steps,
    )
    for feature in features:
        check(counts[feature] == expected[feature], "incomplete audit for " + feature)


def other_workers(own_pid):
    # A shared lock does not cover independently launched clients. Record only
    # the program names, never their arguments or the user's process list.
    listing = subprocess.check_output(["/bin/ps", "-Ao", "pid=,comm="], text=True, errors="replace")
    names = set()
    for line in listing.splitlines():
        fields = line.split(None, 1)
        if len(fields) == 2 and int(fields[0]) != own_pid:
            name = Path(fields[1]).name
            if name in ("InklingBench", "BaselineBench", "OscillaEngine"):
                names.add(name)
    return names


def quiet_start():
    """Bound the wait under the shared lock. Look for work outside the queue."""
    previous = sample()
    for _ in range(5):
        time.sleep(1)
        current = sample()
        if (
            current["gpu_pct"] is not None
            and current["gpu_pct"] <= 5
            and previous["gpu_pct"] is not None
            and previous["gpu_pct"] <= 5
            and current["swapout_pages"] == previous["swapout_pages"]
            and not other_workers(None)
        ):
            return current
        previous = current
    raise ValueError("GPU busy, activity unavailable or swap-outs detected. Skipping launch.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--suite", type=Path, default=ROOT / "tests/fixtures/inkling-short.json")
    parser.add_argument(
        "--reference",
        type=Path,
        help="Exact token archive. Omit only for a fresh comparison starting with mlx.",
    )
    parser.add_argument("--audit", action="store_true")
    parser.add_argument(
        "--require-idle",
        action="store_true",
        help="Check for a quiet GPU and stable swap counter before each launch.",
    )
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path, default=BINARY)
    args = parser.parse_args()
    if os.getenv("OSCILLA_SUITE_LOCK") != LOCK:
        os.execv(
            "/usr/bin/lockf",
            [
                "lockf",
                "-k",
                LOCK,
                "/usr/bin/env",
                "OSCILLA_SUITE_LOCK=" + LOCK,
                sys.executable,
                "-I",
                *sys.argv,
            ],
        )
    model = Path(os.environ["OSCILLA_MODEL_DIR"])
    tasks = json.loads(args.suite.read_text())
    check(
        tasks[0]["name"] == "warm" and len({t["name"] for t in tasks}) == len(tasks) > 1,
        "expected unique requests including warm-up",
    )
    ref = None
    if args.reference:
        reference = list(map(json.loads, args.reference.read_text().splitlines()))
        ref = {r["name"]: r["tokens"] for r in reference}
        check(len(ref) == len(reference), "duplicate reference cases")
        check(all(t["name"] in ref for t in tasks), "missing reference")
    else:
        check(
            args.variants[0] == "mlx" and len(args.variants) > 1,
            "supply a reference or start with mlx",
        )
    check(not args.audit or "mlx" not in args.variants, "audits require native execution")
    for key in args.variants:
        variant(key)
    output = args.output
    output.mkdir(parents=True)
    meta = dict(
        model=model_info(model),
        binary=fingerprint(args.candidate),
        suite=fingerprint(args.suite),
        reference=fingerprint(args.reference) if args.reference else None,
        audit=args.audit,
        require_idle=args.require_idle,
        planned=args.variants,
        runs=[],
    )
    if args.baseline:
        meta["baseline"] = fingerprint(args.baseline)
    suite = args.suite
    if args.audit:
        tasks = [dict(tasks[0], limit=4)]
        suite = output / "audit.json"
        suite.write_text(json.dumps(tasks))
    for index, key in enumerate(args.variants):
        check(shutil.disk_usage(output).free > 8 * 2**30, "low free space")
        opts = variant(key)
        if args.audit:
            opts["OSC_AUDIT"] = "1"
        prefix = output / f"{index}-{key}"
        path = prefix.with_suffix(".jsonl")
        err = prefix.with_suffix(".err")
        env = environment(opts)
        frozen = args.baseline and key in ("mlx", "control", "standard", "tuned")
        binary = args.baseline if frozen else args.candidate
        check(fingerprint(binary) == meta["baseline" if frozen else "binary"], "binary changed")
        workers = other_workers(None)
        before = quiet_start() if args.require_idle else sample()
        with path.open("x") as fo, err.open("x") as fe:
            # Bound the lifetime of this child only. Never stop a different session.
            with subprocess.Popen([binary, model, suite], stdout=fo, stderr=fe, env=env) as proc:
                deadline = time.monotonic() + max(60, len(tasks) * 9)
                try:
                    while proc.poll() is None:
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            now = sample()
                            workers.update(other_workers(proc.pid))
                            check(time.monotonic() < deadline, "time budget exceeded")
                            check(
                                (now["swapout_pages"] - before["swapout_pages"])
                                * os.sysconf("SC_PAGE_SIZE")
                                < 4 * 2**30,
                                "excessive system swap",
                            )
                    check(proc.returncode == 0, f"{key}: see {err}")
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
        after = sample()
        workers.update(other_workers(None))
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
        if ref is None:
            ref = {r["name"]: r["tokens"] for r in rows}
            meta["reference"] = fingerprint(path)
            meta["reference_from_first_mlx"] = True
        validate_rows(tasks, rows, ref, key)
        if args.audit:
            lines = err.read_text().splitlines()
            features = list(filter(None, opts.get("OSC_STEP", "").split(",")))
            counts = {
                k: sum(line.startswith(k + " ") and line.endswith(" true") for line in lines)
                for k in ["expert", "route", "dense q", "dense o", "dense head"] + features
            }
            verify_features(features, counts, rows[0]["nativeBlocks"])
            check(counts["expert"] == rows[0]["nativeBlocks"], "audit missing")
            if opts["OSC_ROUTE"] == "1":
                check(counts["route"] >= counts["expert"], "router skipped")
            for op in filter(None, opts["OSC_DENSE"].split(",")):
                check(counts["dense " + op] > 0, "missing dense audit for " + op)
            print(key, counts, flush=True)
            run = dict(counts=counts)
        else:
            run = dict(
                before=before,
                after=after,
                other_workers_seen=sorted(workers),
                swapout_bytes=(after["swapout_pages"] - before["swapout_pages"])
                * os.sysconf("SC_PAGE_SIZE"),
                **score(rows[1:]),
            )
            print(
                key,
                run["tokens"],
                round(run["decode_tps"], 2),
                round(run["seconds"], 3),
                run["before"]["gpu_pct"],
                run["swapout_bytes"],
                flush=True,
            )
        meta["runs"].append(dict(key=key, options=opts, **run))
        (output / "report.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
