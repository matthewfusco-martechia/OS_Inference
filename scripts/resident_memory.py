"""Summarize a context_capacity.py --resident report without adding overlapping peaks."""
import argparse
import json
from pathlib import Path


def resident(row):
    # See macOS footprint(1). The dirty counter includes swapped/compressed bytes.
    if row["swapped_or_compressed_bytes"] > row["dirty_bytes"]:
        raise ValueError("Inconsistent process counters")
    return (row["dirty_bytes"] - row["swapped_or_compressed_bytes"]
            + row["clean_bytes"] + row["reclaimable_bytes"])


def estimate(snapshot):
    rows = snapshot["rows"]
    total = rows["TOTAL"]
    base = resident(total)
    mapped = rows.get("mapped file")
    # Some Metal-backed mappings show wired bytes larger than even the sum
    # of dirty, clean and reclaimable for that row. The wired pages are in
    # physical RAM. Replace that row by the larger count, assuming maximum
    # overlap. Do not add all wired bytes or the system-wide mincore sample.
    mapped_base = resident(mapped) if mapped else 0
    mapped_wired = mapped["wired_bytes"] if mapped else 0
    if mapped_base > base or mapped_wired > total["wired_bytes"]:
        raise ValueError("Inconsistent mapped file counters")
    adjusted = base - mapped_base + max(mapped_base, mapped_wired)
    return dict(seconds=snapshot["seconds"], resident_columns_bytes=base,
                mapped_resident_columns_bytes=mapped_base, mapped_wired_bytes=mapped_wired,
                wired_bytes=total["wired_bytes"],
                estimated_resident_bytes=max(adjusted, total["wired_bytes"]))


def summarize(data):
    if not data.get("memory_only") or not data.get("runs"):
        raise ValueError("Use a completed --resident report")
    result = dict(
        prompt_sha256=data["prompt_sha256"],
        method=[
            "Compute each snapshot separately. The reported peak is a sampled estimate.",
            "Start with dirty minus swapped or compressed, plus clean and reclaimable.",
            "Replace the mapped file contribution with the larger of its resident columns and its wired bytes.",
            "Use total wired as a floor. Never sum wired or system-wide file cache with the total.",
            "Includes shared memory. Excludes compressed storage and unreported reclaimable file pages.",
            "The difference between processes is not a measurement of RAM freed on the whole machine."
        ], runs=[])
    for run in data["runs"]:
        samples = [estimate(s) for s in run.get("footprint_samples", [])]
        if not run["completed"] or not samples:
            raise ValueError("Missing process samples")
        result["runs"].append(dict(
            engine=run["engine"], sample_count=len(samples),
            peak_estimate=max(samples, key=lambda s: s["estimated_resident_bytes"]),
            peak_wired=max(samples, key=lambda s: s["wired_bytes"]),
            peak_app_footprint_bytes=run["phys_footprint_peak_bytes"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.input.read_text()))
    with args.output.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
