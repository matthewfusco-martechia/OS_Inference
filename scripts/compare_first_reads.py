"""Validate and summarize matched long_context.py runs, retaining every prediction."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, split):
    d = json.loads(path.read_text())
    d.setdefault("document", "dictionary")
    name = path.stem
    size = d["input_tokens"]
    require(d["completed"] and d["reused_tokens"] == 0 and d["swapouts_pages"] == 0,
            f"{name} incomplete, used prior input or swapped")
    require(d["engine"] == "oscilla-q4" and d["model"] == "Qwen3-14B-4bit"
            and d["cache_bits"] == 4 and d["prefill_step"] == 2048
            and d["rope_scaling"] == dict(rope_type="yarn", factor=4, original_max_position_embeddings=32768),
            f"{name} wrong model, context or cache")
    require(size in (8192, 32704) and d["total"] == size + 64 and d["output_length"] == 64,
            f"{name} wrong test length")
    chunks = (size - 1 + 2047) // 2048
    grouped = d.get("grouped_prefill", False)
    groups = chunks // 4 if grouped else chunks
    require((not grouped or split) and d.get("split_prefill", False) == split
            and not d.get("dense_prefill", False)
            and d.get("split_projections", 0) == (39 * 5 * groups if split else 0)
            and d.get("overlapped_attention", 0) == (39 * groups if grouped else 0),
            f"{name} unexpected projection count or mode")
    ids = d["token_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    require(len(ids) == 64 and digest == d["tokens_sha256"], f"{name} malformed token sequence")
    found = re.findall(r"(?<!\d)\d{6}(?!\d)", d["answer"])
    require(len(d["expected"]) == 8 and
            sum(a == b for a, b in zip(found, d["expected"])) == d["correct_positions"],
            f"{name} inconsistent answer score")
    require(all(isinstance(d.get(k), (int, float)) and math.isfinite(d[k])
                for k in ("ttft_s", "first_text_s")) and 0 < d["ttft_s"] <= d["first_text_s"],
            f"{name} invalid duration")
    fields = ("created_unix", "before", "ttft_s", "first_text_s", "decode_tps", "reused_tokens",
              "cache_allocated_bytes", "token_ids", "tokens_sha256", "answer", "correct_positions",
              "swapouts_pages", "split_projections", "grouped_prefill", "overlapped_attention", "exe_sha")
    return d, dict(name=name, **{k: d[k] for k in fields if k in d},
                   peak_gib=d["peak_estimate"]["estimated_resident_bytes"] / 2**30)


def pair(reference, candidate):
    a, old = load(reference, False)
    b, new = load(candidate, True)
    keys = ("seed", "document", "record_positions", "prompt_sha256", "input_tokens", "ram_bytes",
            "cache_allocated_bytes", "mlx_revision", "expected")
    require(all(a[k] == b[k] for k in keys), f"Incompatible pair {reference.name}, {candidate.name}")
    matches = sum(i == j for i, j in zip(a["token_ids"], b["token_ids"]))
    return dict(**{k: a[k] for k in keys}, reference=old, candidate=new, same_predictions=matches,
                same_answer=a["answer"] == b["answer"], saved_pct=100 * (1 - b["ttft_s"] / a["ttft_s"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [f.resolve() for p in args.pair for f in p]
    require(len(paths) == len(set(paths)), "Duplicate trial")
    pairs = [pair(*p) for p in args.pair]
    require(len({p["candidate"].get("grouped_prefill", False) for p in pairs}) == 1,
            "Mixed grouped and column-only measurements")
    for role in ("reference", "candidate"):
        if any("exe_sha" in p[role] for p in pairs):
            digests = {p[role].get("exe_sha") for p in pairs}
            require(len(digests) == 1 and None not in digests, f"Different or missing {role} builds")
    summary = []
    for size in sorted(set(p["input_tokens"] for p in pairs)):
        rows = [p for p in pairs if p["input_tokens"] == size]
        old, new = (statistics.mean(p[role]["ttft_s"] for p in rows) for role in ("reference", "candidate"))
        summary.append(dict(tokens=size, pairs=len(rows), reference_s=old, candidate_s=new,
                            saved_pct=100 * (1 - new / old),
                            predictions_matched=sum(p["same_predictions"] for p in rows),
                            predictions_tested=64 * len(rows)))
    with args.output.open("x") as f:
        json.dump(dict(summary=summary, pairs=pairs), f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(summary, indent=2))
    if any(p["same_predictions"] != 64 or not p["same_answer"] for p in pairs):
        raise SystemExit("Prediction or answer difference. Results saved for investigation.")


if __name__ == "__main__":
    main()
