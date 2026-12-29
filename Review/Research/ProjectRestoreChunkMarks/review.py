"""Narrow receiver-window diagnostics. Run after rechecking the service and cap receipts."""
from hashlib import sha256
from math import isfinite
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
OBSERVER = HERE.parent / "ProjectRestoreCapCheck/study.py"
if OBSERVER.resolve() != OBSERVER or sha256(OBSERVER.read_bytes()).hexdigest() != \
        "416394dd87d8f354a4ef5400070afdf88da7bd3aec0bb6ffd43a52638a1686d7":
    raise ValueError("changed cap verifier")
CAP = runpy.run_path(str(OBSERVER))
V, C, same = CAP["V"], CAP["C"], CAP["same"]
estimate = CAP["A"]["api"]["estimate"]
REFERENCE = "c08f8b14cfab899a99d15e84195b73c9c69cd793ffcf727b97f85379c87e86af"
META = dict(schema=1, slot=1, prefix_rows=16352, prefix_capacity=16384)
RANGES = tuple((lo, min(32703, lo+2044)) for lo in range(16352, 32703, 2044))
HARD, CLOCK = 12 << 30, 1 << 63


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uint(v):
    return type(v) is int and 0 <= v < CLOCK


def strip_marks(row, n=32704, i=9):
    """Remove only the extra field on a copy. The original core checks remain mandatory."""
    require(type(n) is type(i) is int and (n, i) == (32704, 9) and type(row) is dict,
            "invalid command")
    result = row.copy()
    witness = result.pop("chunk_marks", None)
    require(type(witness) is dict and set(witness) == set(META) | {"marks"}, "missing marks")
    same({k: witness[k] for k in META}, META, "receiver metadata")
    calls, disk, roles, boundary = C["expected"](n, i)
    same([row["schema"], row["size"], row["action"], row["run"], row["fit"]],
         [1, n, "fit-edited", "32704-service-09", True], "wrong receiver")
    same([row["admissions"], row["disk"], row["boundary"]], [calls, disk, boundary], "receiver budget")
    turns = row["turns"]
    same([t["role"] for t in turns], roles, "turn order")
    b = turns[2]
    same([b["status"], b["slot"], b["length"], b["limit"], b["usage"]["reused"],
          turns[3]["status"], turns[3]["ids"]],
         ["served", 1, n, 64, 16352, "deferred", []], "receiver or replacement")
    high, last, first = row["peak_mlx_bytes"], b["start_ns"], b["first_ns"]
    require(all(uint(v) for v in (high, last, first)) and 0 < high < HARD and 0 < last < first,
            "turn bounds")
    marks = witness["marks"]
    require(type(marks) is list and len(marks) == 16, "incomplete receiver")
    previous = 0
    for j, mark in enumerate(marks):
        require(type(mark) is list and len(mark) == 7 and all(map(uint, mark)), "invalid mark")
        lo, hi, edge, tick, active, cache, peak = mark
        require((lo, hi) == RANGES[j//2] and edge == j%2 and last < tick < first,
                "unexpected range or order")
        require(0 < active <= peak <= high and previous <= peak and cache <= 1 << 40,
                "invalid counter")
        last, previous = tick, peak
    return result


def _sweeps(rec):
    """Raw wall sampling spans in the parent's monotonic, process-relative clock."""
    samples, spans = rec["trace"]["samples"], rec.get("sweep_ns")
    require(uint(rec["elapsed_ns"]) and type(samples) is list and type(spans) is list and
            len(samples) == len(spans) >= 2, "missing sample spans")
    observations = []
    last_end = last_tick = 0
    for sample, span in zip(samples, spans, strict=True):
        require(type(span) is list and len(span) == 2 and all(map(uint, span)), "invalid span")
        start, end = span
        seconds = sample["seconds"]
        require(type(seconds) in (int, float) and isfinite(seconds) and 0 < seconds <= 641, "poll clock")
        tick = round(seconds * 1e9)
        require(last_end < start < end <= rec["elapsed_ns"] and last_tick < tick
                and start - 1000 <= tick <= end + 1000, "poll outside span or nonchronological")
        observations.append((start, end, estimate(sample)))
        last_end, last_tick = end, tick
    return observations


def _analyze(rec, reference):
    row = strip_marks(rec["row"])
    require(CAP["fingerprints"](row) == CAP["fingerprints"](reference["row"]),
            "different service result")
    samples = _sweeps(rec)
    offset = row["entry_offset_ns"]
    require(uint(offset) and offset > 0, "missing entry offset")
    scope = V["complete"](32704, 9, dict(rec, row=row), estimate)
    process_high = scope["peak_sample_bytes"]
    require(0 < process_high < HARD and scope["limit_changed"], "unexpected cap or process peak")
    ties = sum(v == process_high for _, _, v in samples)
    phases = rec["phases"]["marks"]
    mlx_high = phases[-1]["peak"]
    marks = rec["row"]["chunk_marks"]["marks"]
    require(phases[8]["peak"] <= marks[0][6] <= marks[-1][6] <= phases[9]["peak"],
            "peak crossed phase")
    covered, first_high, chunks = None, None, []
    for index in range(8):
        before, after = marks[2*index:2*index+2]
        lo, hi, _, t0, a0, c0, p0 = before
        _, _, _, t1, a1, c1, p1 = after
        start, end = t0+offset, t1+offset
        require(phases[8]["offset_ns"] < start < end < phases[9]["offset_ns"],
                "wrong phase clock")
        # Poll timestamp alone does not establish that collection was contained.
        inside = [v for left, right, v in samples if start < left < right < end]
        hits = inside.count(process_high)
        if hits == ties:
            covered = index
        # A sticky high reached earlier or in a gap must never be assigned here.
        if p0 < mlx_high == p1:
            first_high = index
        chunks.append(dict(index=index, lo=lo, hi=hi, start_ns=start, end_ns=end, elapsed_ns=t1-t0,
                           pre_active=a0, post_active=a1, pre_cache=c0, post_cache=c1,
                           pre_peak=p0, post_peak=p1, samples=len(inside),
                           sampled_peak_bytes=max(inside, default=None), peak_sweeps=hits))
    return dict(schema=1, chunks=chunks, peak_ticks=ties,
                peak_sweeps=sum(c["peak_sweeps"] for c in chunks),
                process_peak_bytes=process_high, peak_chunk=covered,
                mlx_peak_bytes=mlx_high, mlx_first_peak_chunk=first_high,
                same_chunk=covered is not None and covered == first_high)


def analyze(rec, reference):
    """Use the exact original sealed 09. The parent supervisor authenticates the full seal."""
    require(CAP["digest"](CAP["encode"](reference)) == REFERENCE, "unreviewed 09 reference")
    return _analyze(rec, reference)
