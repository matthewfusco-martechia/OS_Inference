"""Recompute the five aggregate observations without requiring a model or device."""
from hashlib import sha256
import json
from pathlib import Path


def need(ok, detail):
    if not ok:
        raise ValueError(detail)


def analyze(data):
    # Admission uses (in, out), but the collector stores (out, in). Keep named counts.
    need(data["admission_delta"] == {"in": 0, "out": 0}, "unexpected prelaunch refusal")
    need(type(data["exit"]) is int and data["exit"] == -9 and
         type(data["outer"]) is int and data["outer"] == 1, "process outcome")
    need(data["guard"] == "swap" and data["event"] is False and data["fallback"] == "unrun",
         "unexpected evidence")
    for key in ("in", "out"):
        need(type(data["system_pages"][key]) is int and data["system_pages"][key] >= 0, "swap counter")
    need(data["system_pages"] == {"in": 4, "out": 0}, "swap direction or amount")
    need(type(data["elapsed_ns"]) is int and data["elapsed_ns"] == 5552007416, "elapsed")
    times = [0]
    estimates = []
    for sample in data["observations"]:
        need(len(sample) == 5 and all(type(x) is int and x >= 0 for x in sample), "observation")
        us, resident, wired, mapped_resident, mapped_wired = sample
        need(0 < mapped_resident <= resident and 0 < mapped_wired <= wired, "missing or inconsistent mapping")
        times.append(us * 1000)
        v = max(wired, resident + max(0, mapped_wired - mapped_resident))
        need(0 < v < 12 * 2**30, "memory")
        estimates.append(v)
    times.append(data["elapsed_ns"])
    gaps = [b - a for a, b in zip(times, times[1:])]
    need(len(estimates) == 5 and 0 < min(gaps) and max(gaps) <= 1_500_000_000, "coverage")
    need(max(estimates) == 9786000320, "sampling mismatch")
    return dict(decision="hold", sampled_bytes=max(estimates), longest_gap_ns=max(gaps),
                additional_swap_in_bytes=data["system_pages"]["in"] * 16384,
                verified_answers=0, latency_eligible=False)


def record():
    body = Path(__file__).with_name("pilot03.json").read_bytes()
    need(sha256(body).hexdigest() == "0bb556fc2fb2a689b0ff624d861316680d383d5bc9781e517f52952a907344b8",
         "aggregate digest")
    return json.loads(body)


if __name__ == "__main__":
    print(json.dumps(analyze(record()), sort_keys=True))
