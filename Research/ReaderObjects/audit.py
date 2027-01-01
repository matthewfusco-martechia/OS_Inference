"""Check the public object-stage summary without starting an engine."""
import hashlib
import json
from pathlib import Path

PIN = "e2bab1a91bdba91b003ff1ccefa125e7fbb7b09fc9d635d63a722f802b2320de"
SOURCES = ("Engine.cpp", "ProjectBudget.cpp", "ProjectPrefix.cpp",
           "Checkpoint.mm", "MetalBackend.mm", "ArchiveIO.cpp")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(raw):
    require(hashlib.sha256(raw).hexdigest() == PIN, "different summary")
    return json.loads(raw)


def review(data):
    expected = {"units", "total_ns", "guard_samples", "idle", "gpu", "final_load",
                "wired_range", "swap_change", "source_files", "exits",
                "first_summary", "replay", "link", "launched", "model",
                "timing", "promote", "decision"}
    require(type(data) is dict and set(data) == expected, "scope")
    for key in ("promote", "link", "launched", "model", "timing"):
        require(data[key] is False, key)
    require(data["first_summary"] == "syntax error before execution" and
            data["replay"] == "separate verified summary", "postprocessing")
    require(data["decision"] == "objects reproduced" and
            type(data["source_files"]) is int and data["source_files"] == 25,
            "source scope")
    for key, length in (("swap_change", 2), ("exits", 3)):
        values = data[key]
        require(type(values) is list and len(values) == length and
                all(type(v) is int and v == 0 for v in values), key)
    require(len(data["idle"]) == len(data["gpu"]) == 3 and
            len(data["final_load"]) == 4, "load coverage")
    for idle, gpu in list(zip(data["idle"], data["gpu"])) + data["final_load"]:
        require(type(gpu) is int and 0 <= gpu <= 15 and len(idle) == 2 and
                all(type(v) is int and 65 <= v <= 100 for v in idle), "load")
    low, high = data["wired_range"]
    require(type(low) is type(high) is int and 0 < low <= high and
            high > 208531, "retain the separate model exclusion")
    require(type(data["units"]) is list and len(data["units"]) == 12, "coverage")
    last = 0
    inside = 0
    sizes = {}
    for i, row in enumerate(data["units"]):
        require(type(row) is list and len(row) == 10, "row")
        unit, batch, status, log, size, count, start, stop, same, old = row
        require(all(type(x) is int for x in row[1:8]), "integer")
        require(unit == SOURCES[i % 6] and batch == 1 + i // 6, "order")
        require(status == log == 0 and count >= 2 and last < start < stop, "exit")
        require(size > 0 and sizes.setdefault(unit, size) == size and
                same is True and old is True, "object comparison")
        last = stop
        inside += count
    require(type(data["guard_samples"]) is int and
            data["guard_samples"] >= max(29, inside), "guards")
    require(type(data["total_ns"]) is int and
            last <= data["total_ns"] < 60_000_000_000, "deadline")
    return dict(pairs=len(sizes), bytes_per_batch=sum(sizes.values()),
                model_eligible=False, inference_measured=False)


if __name__ == "__main__":
    print(review(read(Path(__file__).with_name("observed.json").read_bytes())))
