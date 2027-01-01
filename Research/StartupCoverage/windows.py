"""Intersect saved observer intervals with the uncapped fresh request's phase markers."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

REPLAY = Path(__file__).resolve().parent.parent/"MemorySampling"/"align.py"
if sha256(REPLAY.read_bytes()).hexdigest() != "c635179c05ad6ac2d1bb4e3609ced8bd25c8c5f148fe44f11f8ff74682f15c02":
    raise ValueError("review version")
A = runpy.run_path(str(REPLAY))
check = A["check"]


def coverage(samples, begin, end):
    """A straddling observer call cannot locate a point measurement within a phase."""
    check(type(begin) is type(end) is int and 0 <= begin < end, "phase")
    inside, straddling = [], []
    total = prior = 0
    for i, row in enumerate(samples):
        start, at, finish = (row[k] for k in ("start_ns", "at_ns", "end_ns"))
        check(all(type(t) is int for t in (start, at, finish))
              and prior < start <= at <= finish and start < finish, "sample clock")
        prior = finish
        overlap = min(finish, end) - max(start, begin)
        if overlap <= 0:
            continue
        total += overlap
        if start >= begin and finish <= end:
            inside.append(i)
        else:
            straddling.append(i)
    return dict(interval_ns=end-begin, observer_ns=total, inside=inside, straddling=straddling)


def analyze():
    raw = A["read"](A["FRESH"])
    other = A["read"](A["PAGED"])
    memory, fence = raw["model_memory"], raw["endpoint"]
    samples, phases = memory["samples"], memory["phases_ns"]
    check(len(phases) == 6 and phases[4] < phases[5] < fence["d_ns"], "phase order")
    check(other["markers"] == [0, 1, 2, 3] and "phases_ns" not in other, "second trace")
    startup = coverage(samples, 0, phases[3])
    work = coverage(samples, phases[3], phases[4])
    hold = coverage(samples, fence["d_ns"], fence["release_ns"])
    rows = [A["normalize"](s["start_ns"], s["end_ns"], s["bytes"]) for s in samples]
    check(hold["inside"] == [fence["sample"]] and fence["sample"] == len(rows)-1, "last observation")
    check(not any(p["straddling"] for p in (startup, work, hold)), "phase overlap")
    check(startup["inside"] + work["inside"] + hold["inside"] == list(range(len(rows))), "unplaced sample")
    return dict(startup=startup, generation_and_audit=work, terminal_hold=hold,
                first_begin_minus_pre_generation_ns=rows[0]["begin"]-phases[3],
                last_minus_penultimate_bytes={k:rows[-1][k]-rows[-2][k]
                    for k in ("estimate", "mapped_wired", "wired_other")},
                pre_generation_rss_high_bytes=memory["rss_high_bytes"][3],
                interrupted_phase_coverage=None, qualified=False)


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, sort_keys=True))
