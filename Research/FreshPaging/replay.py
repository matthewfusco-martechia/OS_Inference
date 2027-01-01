"""Offline classification of one interrupted position. Never launches or resumes work."""
import hashlib
import json
from pathlib import Path

PIN = "a7b27606726b124121be4843c6d74abe9e53d998cf20b719becf0e8df8ccc486"
GIB = 1 << 30
SECOND = 10**9
MISSING = {"mlx_peak", "answer", "active", "first_text", "done"}
EXPECTED = {
    "schema": 1, "case": "fresh_then_empty_archive", "ids": 8192,
    "mode": "same_allocator_limit", "target_reuse": 0, "markers": [0, 1, 2, 3],
    "reason": "swap", "position": 0, "postflight": "postflight", "phase": "incomplete",
    "child": -9, "supervisor": 1, "wrapper": 1, "reviewer": 0, "fresh": True,
    "fallback": False, "interval_started": False, "accepted": 0, "limit": 12 * GIB,
}
DYNAMIC = {"samples", "cleanup_end_ns", "window_free_pct", "cpu_idle", "gpu",
           "wired_pages", "swap_delta"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def ints(row, size, low=0, high=None):
    need(type(row) is list and len(row) == size, "row size")
    need(all(type(n) is int and low <= n and (high is None or n <= high)
             for n in row), "range")


def inspect(row):
    need(type(row) is dict and set(row) == set(EXPECTED) | MISSING | DYNAMIC, "schema")
    for key, value in EXPECTED.items():
        need(type(row[key]) is type(value) and row[key] == value, key)
    ints(row["markers"], 4)
    need(all(row[key] is None for key in MISSING), "missing result")
    ints(row["window_free_pct"], 2, 32, 100)
    ints(row["gpu"], 5, 0, 15)
    idle = row["cpu_idle"]
    need(type(idle) is list and len(idle) == 5, "admission")
    for pair in idle:
        ints(pair, 2, 65, 100)
    wired = row["wired_pages"]
    need(type(wired) is list and len(wired) == 3, "brackets")
    for pair in wired:
        ints(pair, 2, 1)
    ints(row["swap_delta"], 2)
    need(row["swap_delta"] == [36, 0], "swap direction or magnitude")
    samples = row["samples"]
    need(type(samples) is list and len(samples) == 9, "sample count")
    end = 0
    high = []
    for sample in samples:
        ints(sample, 7)
        left, right, resident, total_wired, mapped, mapped_wired, combined = sample
        need(end < left <= right and right - end <= 1_500_000_000, "sample coverage")
        need(0 < mapped <= resident and 0 < mapped_wired <= total_wired, "mapped")
        need(combined == 0, "process combined counter")
        estimate = max(total_wired, resident + max(0, mapped_wired - mapped))
        need(0 < estimate < row["limit"], "sample limit")
        high.append(estimate)
        end = right
    cleanup = row["cleanup_end_ns"]
    need(type(cleanup) is int and end < cleanup <= 640 * SECOND and
         cleanup - end <= 1_500_000_000, "tail")
    return dict(decision="hold_fresh_paging", fresh_launch=True, fallback_launch=False,
                observed_high_bytes=max(high), observations=len(high),
                wired_page_range=[min(map(min, wired)), max(map(max, wired))],
                system_swapins=row["swap_delta"][0], system_swapouts=row["swap_delta"][1],
                final_observation_to_cleanup_ns=cleanup - end,
                verified=0, timed=False, memory_qualified=False, can_continue=False)


def replay(blob):
    need(hashlib.sha256(blob).hexdigest() == PIN, "aggregate changed")
    return inspect(json.loads(blob))


if __name__ == "__main__":
    print(json.dumps(replay(Path(__file__).with_name("observed.json").read_bytes()),
                     sort_keys=True))
