"""Estimate the GPU compute time and gaps per token on the Inkling short suite."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling_compare import BINARY, LOCK, ROOT, check, fingerprint, model_info, sample
from inkling_kernels import quiet_start, validate_rows
from inkling_profiles import environment, variant


def compute_intervals(xml):
    # xctrace can emit a reference to an earlier value in place of any cell.
    labels = {}
    active = []
    tags = {"process", "gpu-channel-name", "gpu-state", "start-time", "duration"}
    for _, element in ET.iterparse(xml):
        if "id" in element.attrib and element.tag in tags:
            labels[element.get("id")] = (element.get("fmt"), element.text)
        if element.tag != "row":
            continue
        row = {
            cell.tag: labels[cell.get("ref", cell.get("id"))]
            for cell in element
            if cell.tag in tags
        }
        element.clear()
        # Some system events have a sentinel instead of a process.
        if not tags.issubset(row):
            continue
        if (
            (row["process"][0] or "").startswith("InklingBench (")
            and row["gpu-state"][0] == "Active"
            and row["gpu-channel-name"][0] == "Compute"
        ):
            start = int(row["start-time"][1])
            active.append((start * 1e-9, (start + int(row["duration"][1])) * 1e-9))
    check(active, "missing InklingBench compute events")
    return sorted(active)


def windows(rows, intervals, trim=0.05):
    # Anchor on the final synchronized request. Trim both edges to reduce
    # attribution errors from host work between requests.
    end = max(t for _, t in intervals)
    result = {}
    for row in reversed(rows):
        duration = row["seconds"] - row["first"]
        a, b = end - duration + trim, end - trim
        check(intervals[0][0] <= a < b, "trace or request too short")
        events = [(max(a, s), min(b, t)) for s, t in intervals if t > a and s < b]
        check(events, "no active compute in decode window")
        # Union concurrent intervals, including overlapping command buffers.
        last, busy = a, 0.0
        for start, stop in events:
            busy += max(0.0, stop - max(last, start))
            last = max(last, stop)
        count = (len(row["tokens"]) - 1) * (b - a) / duration
        check(count > 0, "no timed tokens")
        result[row["name"]] = dict(
            decode_tps=count / (b - a),
            tokens=len(row["tokens"]),
            gpu_compute_pct=100 * busy / (b - a),
            compute_ms_per_token=1000 * busy / count,
            gap_ms_per_token=1000 * max(0.0, b - a - busy) / count,
            intervals_per_token=len(events) / count,
            median_interval_us=statistics.median(t - s for s, t in events) * 1e6,
        )
        end -= row["seconds"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=BINARY)
    parser.add_argument("--profile", default="compact")
    parser.add_argument(
        "--require-idle",
        action="store_true",
        help="Check for a quiet GPU and stable swap counter before recording.",
    )
    args = parser.parse_args()
    if os.environ.get("OSCILLA_SUITE_LOCK") != LOCK:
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
    check(not args.output.exists(), "use a new output file")
    model = Path(os.environ["OSCILLA_MODEL_DIR"]).resolve()
    candidate = args.candidate.resolve()
    check(candidate.name == "InklingBench", "expected the InklingBench executable")
    suite = ROOT / "tests/fixtures/inkling-short.json"
    ref = {r["name"]: r["tokens"] for r in map(json.loads, args.reference.read_text().splitlines())}
    opts = variant(args.profile)
    meta = dict(
        binary=fingerprint(candidate),
        suite=fingerprint(suite),
        model=model_info(model),
        reference=fingerprint(args.reference),
        key=args.profile,
        options=opts,
        require_idle=args.require_idle,
    )
    arguments = [arg for k, v in opts.items() for arg in ("--env", f"{k}={v}")]
    # Keep the system trace and generated text in a private temporary directory.
    # Only the two case summaries for this executable leave that directory.
    with tempfile.TemporaryDirectory(prefix="inkling-timing-") as temp:
        work = Path(temp)
        trace, log, xml = work / "timing.trace", work / "answers.jsonl", work / "intervals.xml"
        before = quiet_start() if args.require_idle else sample()
        subprocess.run(
            [
                "xcrun",
                "xctrace",
                "record",
                "--template",
                "Metal System Trace",
                "--time-limit",
                "50s",
                "--output",
                trace,
                "--target-stdout",
                log,
                *arguments,
                "--launch",
                "--",
                candidate,
                model,
                suite,
            ],
            env=environment(opts),
            check=True,
            timeout=180,
        )
        after = sample()
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
        validate_rows(json.loads(suite.read_text()), rows, ref, args.profile)
        with xml.open("wb") as handle:
            subprocess.run(
                [
                    "xcrun",
                    "xctrace",
                    "export",
                    "--input",
                    trace,
                    "--xpath",
                    "/trace-toc/run[@number='1']/data/table[@schema='metal-gpu-intervals']",
                ],
                stdout=handle,
                check=True,
                timeout=120,
            )
        active = compute_intervals(xml)
    meta.update(
        active_intervals=len(active),
        edge_trim_seconds=0.05,
        swapout_bytes=(after["swapout_pages"] - before["swapout_pages"])
        * os.sysconf("SC_PAGE_SIZE"),
        before_gpu_pct=before["gpu_pct"],
        cases=windows(rows[1:], active),
    )
    with args.output.open("x") as handle:
        handle.write(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["cases"], indent=2))


if __name__ == "__main__":
    main()
