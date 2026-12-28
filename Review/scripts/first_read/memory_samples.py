"""Recompute sampled process peaks from the two attention experiments.

Collect from the private raw traces with --collect on the isolated test host.
Replay from the sanitized tables with only the attention3 folder argument.
Only the relative process time, relative system time and ten counts in bytes
are retained per sample. The mapped file counters are zero if absent.
"""
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

counters = ("dirty_bytes", "swapped_or_compressed_bytes", "clean_bytes",
            "reclaimable_bytes", "wired_bytes")
columns = ["process_s", "system_s"] + [f"{k}_{f}" for k in ("total", "mapped") for f in counters]


def require(valid, message):
    if not valid:
        raise ValueError(message)


def estimated_bytes(sample):
    require(len(sample) == len(columns), "Bad counter count")
    require(all(type(x) is int and x >= 0 for x in sample[2:]), "Invalid byte count")
    total, mapped = sample[2:7], sample[7:]

    def resident(r):
        return r[0] - r[1] + r[2] + r[3]

    extra = max(mapped[4] - resident(mapped), 0)
    return max(resident(total) + extra, total[4])


def collect(root, row):
    require(re.fullmatch("[a-z0-9-]+", row["id"]), "Invalid trial identifier")
    raw = json.loads((root / "raw" / (row["id"] + ".json")).read_text())
    require(raw["completed"] and raw["input_tokens"] == row["n"], "Incomplete raw record")
    for key in ("prompt_sha256", "tokens_sha256", "token_ids", "answer", "ttft_s",
                "cache_allocated_bytes", "reused_tokens", "swapouts_pages"):
        require(raw[key] == row[key], "Wrong source " + key)
    result = []
    for item in raw["samples"]:
        p = item["process"]
        if not p:
            continue
        r = p["rows"]
        sample = [p["seconds"], item["system"]["seconds"]]
        sample += [r["TOTAL"][key] for key in counters]
        sample += [r["mapped file"][key] for key in counters] if "mapped file" in r else [0]*5
        require(estimated_bytes(sample) == p["estimate"]["estimated_resident_bytes"],
                "Disagreement with process monitor")
        result.append(sample)
    return result


def verify(data, items):
    require(data["columns"] == columns, "Column order")
    traces = data["traces"]
    require(list(traces) == list(items), "Missing or reordered trial")
    count = 0
    for name, (_, row) in items.items():
        trace = traces[name]
        require(len(trace) == row["samples"] >= 10, "Sample count")
        require(all(math.isfinite(t) and t >= 0 for s in trace for t in s[:2]), "Invalid time")
        require(all(a[0] < b[0] for a, b in zip(trace, trace[1:])), "Clock order")
        values = [estimated_bytes(s)/2**30 for s in trace]
        require(max(values) == row["peak_gib"], "Peak disagreement " + name)
        late = [v for s, v in zip(trace, values) if s[1] > row["ttft_s"] + 3]
        require(late and median(late[-4:]) == row["late_gib"], "Late memory disagreement " + name)
        count += len(trace)
    return count


def main(folder, publish):
    items = {}
    for root, filename in ((folder.parent / "attention2", "trials.json"), (folder, "screens.json")):
        for record in json.loads((root / filename).read_text()):
            if record["ok"]:
                key = root.name + "/" + record["id"]
                require(key not in items, "Duplicate trial")
                items[key] = (root, record)
    require(len(items) == 40, "Expected 37 completed comparisons and three new runs")
    file = folder / "memory.json"
    if publish:
        traces = {key: collect(root, row) for key, (root, row) in items.items()}
        data = dict(columns=columns, traces=traces)
    else:
        data = json.loads(file.read_text())
    count = verify(data, items)
    if publish:
        # Keep one trace per line and include no other process or machine metadata.
        rows = [json.dumps(k) + ":" + json.dumps(t, separators=(",", ":"), allow_nan=False)
                for k, t in data["traces"].items()]
        file.write_text('{"columns":' + json.dumps(columns) + ',"traces":{\n' +
                        ",\n".join(rows) + "\n}}\n")
    print(f"PASS   {len(items)} process peaks and late estimates from {count} samples")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] == ["--collect"])
