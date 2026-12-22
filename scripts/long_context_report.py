"""Join one set of matched long_context.py runs, keeping inputs and measurements auditable."""
import argparse
import json
from pathlib import Path


def comparison(run, reference):
    if not reference or not (run["completed"] and reference["completed"]):
        return None
    a, b = run["token_ids"], reference["token_ids"]
    wrong = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    # A natural answer ends at the first stop. Include that stop when it exists.
    end = run["answer_tokens"] + 1
    ref_end = reference["answer_tokens"] + 1
    return dict(reference=reference["engine"], answer_text_equal=run["answer"] == reference["answer"],
                through_stop_equal=a[:end] == b[:ref_end], identical=not wrong,
                first_different_token=1 + wrong[0] if wrong else None,
                same_positions=len(a) - len(wrong))


def summarize(paths):
    groups = {}
    for path in paths:
        run = json.loads(path.read_text())
        if not run.get("system_after"):
            raise ValueError(f"Still running or interrupted: {path.name}")
        if run["completed"] and len(run["token_ids"]) != run["output_length"]:
            raise ValueError(f"Incomplete decode: {path.name}")
        group = groups.setdefault(run["total"], {})
        if run["engine"] in group:
            raise ValueError("Select only one trial per context and engine")
        for other in group.values():
            for field in ("model", "rope_scaling", "mlx_revision", "prompt_sha256",
                          "input_tokens", "output_length", "prefill_step", "ram_bytes"):
                if run[field] != other[field]:
                    raise ValueError(f"Mismatched {field} at {run['total']} tokens")
        group[run["engine"]] = run

    rows = []
    for total, group in sorted(groups.items()):
        for name, run in sorted(group.items()):
            snapshots = [s["process"] for s in run["samples"] if s["process"]]
            peak = run.get("peak_estimate", {}).get("estimated_resident_bytes")
            if run["completed"] and (not snapshots or not peak):
                raise ValueError(f"Missing process memory sample for {name} at {total}")
            fields = ("engine", "total", "input_tokens", "output_length", "model", "rope_scaling",
                      "mlx_revision", "prompt_sha256", "tokens_sha256", "before", "created_unix",
                      "completed", "error", "stopped_by_guard", "max_seconds", "max_swapout_gib",
                      "mlx_wired_gib", "ttft_s", "decode_tps", "peak_rss_bytes",
                      "phys_footprint_peak_bytes", "answer", "answer_tokens", "correct_positions",
                      "expected", "exact_answer", "swap_before_mib", "swap_after_mib")
            row = {k: run.get(k) for k in fields}
            row.update(
                ram_samples=len(snapshots), peak_estimated_resident_bytes=peak,
                peak_sampled_dirty_bytes=max((s["rows"]["TOTAL"]["dirty_bytes"]
                                              for s in snapshots), default=None),
                machine_swapout_bytes=run["swapouts_pages"] * run["page_bytes"],
                cache_allocated_bytes=run.get("cache_allocated_bytes", run.get("cache", {}).get("allocated_bytes")),
                cache_bits=4 if name.endswith("-q4") else 16,
                vs_mlx=comparison(run, group.get("mlx")),
                vs_mlx_q4=comparison(run, group.get("mlx-q4")))
            rows.append(row)
    return dict(runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.inputs)
    with args.output.open("x") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
