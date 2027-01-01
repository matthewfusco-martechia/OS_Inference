"""Compare the nine shared sample positions in two archived M5 Pro diagnostics."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
FRESH = "FallbackAdmission"
PAGED = "FreshPaging"
CHECKS = {
    FRESH: "0ec7c5098ed8599f8e780ad43cead5ee97f205a9251ccc1e35a846a335b97f81",
    PAGED: "54d16a379061426e29b906096724abf2460004e733dc78a20be34e4ba7b4f0c9",
}
PAGE = 16384


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(key):
    folder = HERE.parent / key
    path = folder / "replay.py"
    record = folder / "observed.json"
    check(path.resolve(strict=True) == path and record.resolve(strict=True) == record, "path")
    check(sha256(path.read_bytes()).hexdigest() == CHECKS[key], "review changed")
    original = runpy.run_path(str(path))
    blob = record.read_bytes()
    check(sha256(blob).hexdigest() == original["PIN"], "aggregate changed")
    data = json.loads(blob)
    result = original["replay"](data if key == FRESH else blob)
    expected = "hold_fallback_gpu" if key == FRESH else "hold_fresh_paging"
    check(result["decision"] == expected, "classification changed")
    return data


def normalize(start, end, counters):
    resident, wired, mapped, locked, combined = counters
    check(all(type(n) is int for n in (start, end, *counters)), "counter type")
    check(0 < start <= end and 0 < mapped <= resident and 0 < locked <= wired, "category")
    check(combined == 0, "different process counter")
    estimate = max(wired, resident + max(0, locked - mapped))
    return dict(begin=start, end=end, estimate=estimate, resident_other=resident-mapped,
                wired_other=wired-locked, mapped_wired=locked)


def align(a, b):
    """Position join. Never interpolate, move samples or fill an interrupted tail."""
    check((len(a), len(b)) == (14, 9), "missing samples")
    for stream in (a, b):
        check(all(x["end"] < y["begin"] for x, y in zip(stream, stream[1:])), "sample order")
    rows = []
    for index, (x, y) in enumerate(zip(a, b), 1):
        # Require mutual nearest neighbours in relative sample end time.
        distance = abs(y["end"] - x["end"])
        for point, series in ((x, b), (y, a)):
            check(all(distance < abs(point["end"] - s["end"])
                      for j, s in enumerate(series, 1) if j != index), "ambiguous match")
        check(x["mapped_wired"] == y["mapped_wired"], "different mapped wiring")
        rows.append(dict(index=index, end_gap_ns=distance,
                         overlap_ns=max(0, min(x["end"], y["end"])-max(x["begin"], y["begin"])),
                         mapped_wired=x["mapped_wired"],
                         estimate_delta=y["estimate"]-x["estimate"],
                         other_resident_delta=y["resident_other"]-x["resident_other"],
                         other_wired_delta=y["wired_other"]-x["wired_other"]))
    return rows


def report():
    a, b = read(FRESH), read(PAGED)
    check(a["admission"]["window_free_pct"] == b["window_free_pct"] == [57, 57],
          "admission endpoints")
    check(a["result"]["processed"] == b["ids"] == 8192 and
          a["result"]["reused"] == b["target_reuse"] == 0, "input plan")
    left = [normalize(t["start_ns"], t["end_ns"], t["bytes"])
            for t in a["model_memory"]["samples"]]
    right = [normalize(t[0], t[1], t[2:]) for t in b["samples"]]
    rows = align(left, right)
    # Counts after the failed launch cannot be inferred from the completed process.
    brackets = {}
    for name, pair in zip(("before_stamp", "after_stamp", "last"), b["wired_pages"]):
        other = a["pages_16k"][name]["Pages wired down"]
        check(pair[0] == pair[1] and other[0] == other[1], "nonconstant bracket")
        brackets[name] = (pair[0]-other[0])*PAGE
    overlap = [t["index"] for t in rows if t["overlap_ns"] > 0]
    return dict(system_wired_delta_bytes=brackets, sample_deltas=rows,
                overlapping_relative_windows=overlap, fresh_only_tail=len(left)-len(right),
                largest_end_gap_ns=max(r["end_gap_ns"] for r in rows),
                fresh_first_nine_max=max(x["estimate"] for x in left[:len(right)]),
                interrupted_nine_max=max(x["estimate"] for x in right),
                fresh_all_max=max(x["estimate"] for x in left),
                decision="hold", qualified=False, mitigation_measured=False)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
