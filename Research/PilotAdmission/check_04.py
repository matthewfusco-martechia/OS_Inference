"""Reconstruct the two partial startup records, with no credit for an unfinished answer."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE / "check_03.py"))
need = OLD["need"]


def record():
    raw = (HERE / "pilot04.json").read_bytes()
    need(sha256(raw).hexdigest() == "3c230c6dcf6b55f050c432b0768e28368a0058e602005cc926a1ae743dd2e61e",
         "public record changed")
    return json.loads(raw)


def identical(value, expected):
    # JSON bools must never count as zero or one.
    return json.dumps(value, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True)


def sample(row):
    need(type(row) is list and len(row) == 6 and all(type(x) is int and x >= 0 for x in row), "sample")
    us, resident, wired, mapped, mapped_wired, combined = row
    need(0 < mapped <= resident and 0 < mapped_wired <= wired, "mapped file")
    nonmapped = resident - mapped
    estimate = max(wired, nonmapped + max(mapped, mapped_wired))
    need(0 < estimate < 12 << 30, "process cap")
    return us * 1000, nonmapped, estimate, combined


def analyze(data):
    old = OLD["record"]()
    ref = OLD["analyze"](old)
    need(identical(data["admission_delta"], {"in": 0, "out": 0}), "prelaunch counters")
    need(identical(data["post_sweep"], {"observations": 9, "elapsed_ns": 98999742000,
                                        "system_pages": {"in": 0, "out": 0}}), "quiet interval")
    need(identical(data["prelaunch"], {"cpu_idle": [92, 94], "gpu_busy": 0}), "prelaunch load")
    need(data["same_executable_as_03"] is True and data["guard"] == old["guard"] and
         identical(data["system_pages"], old["system_pages"]), "changed failure")
    need(identical([data[k] for k in ("exit", "wrapper", "outer", "elapsed_ns")],
                   [-9, 1, 1, 3706946667]) and data["event"] is False and data["fallback"] == "unrun",
         "outcome")
    rows = data["observations"]
    need(len(rows) == 3, "coverage")
    live = [sample(row) for row in rows]
    times = [0, *(s[0] for s in live), data["elapsed_ns"]]
    gaps = [b - a for a, b in zip(times, times[1:])]
    need(0 < min(gaps) and max(gaps) <= 1_500_000_000, "sample times")
    earlier = data["historical_third_observation"]
    trio = [earlier, old["observations"][2] + [0], rows[2]]
    points = [sample(row) for row in trio]
    need(all(2_900_000_000 <= x[0] < 3_000_000_000 for x in points) and
         {row[4] for row in trio} == {8307916800}, "sample alignment")
    high = max(s[2] for s in live)
    need(high == 10075767888 and [s[3] for s in live] == [0, 9764864, 8896512], "reported observations")
    return dict(decision="hold", comparison="partial", sampled_bytes_04=high,
                sampled_bytes_03=ref["sampled_bytes"], max_gap_ns=max(gaps),
                nonmapped_change_04_vs_01=points[2][1] - points[0][1],
                nonmapped_change_04_vs_03=points[2][1] - points[1][1],
                combined_counter_max=max(s[3] for s in live),
                swap_in_bytes_per_attempt=ref["additional_swap_in_bytes"],
                owner_known=False, verified_answers=0, latency_eligible=False)


if __name__ == "__main__":
    print(json.dumps(analyze(record()), sort_keys=True))
