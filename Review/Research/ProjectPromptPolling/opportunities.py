"""Read only the sealed warm generation controls. Never consume a timing panel in progress."""
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

EVIDENCE = Path(__file__).resolve().parents[2] / "docs/prefill/project-cycle2/evidence"
PINS = {
    8192: ("w-screen-8192-02", "fc92438d120e6f797efa71448b9c757e73a1937ac2cc136d56b2ace3e9f21ff4"),
    32704: ("w-screen-32704-01", "1a936ada18b679979e4ec05124d48eb53de98002878981c23eb67801c1c8a3ba"),
}
DECODE = (4, 5, 6, 7, 10, 11, 12, 13)
GRID = tuple(ms * 10**6 for ms in range(50, 1437, 14))


def check(result, reason):
    if not result:
        raise ValueError(reason)


def pinned(folder, key, pin):
    path = folder / key
    check(path.resolve() == path, "unexpected link")
    data = path.read_bytes()
    check(sha256(data).hexdigest() == pin, "published seal changed")
    return json.loads(data)


def inputs(n):
    name, pin = PINS[n]
    root = EVIDENCE / name
    index = pinned(root, "index.json", pin)
    report = pinned(root, "verified.json", index["report_sha256"])
    check(index["study"]["stopped"] is False and report["summary"]["complete"]
          and len(report["runs"]) == 16, "incomplete screen")
    calls = tuple(i for i, job in enumerate(report["runs"]) if job["mode"] == "decode")
    check(calls == DECODE, "wrong controls")
    return [(i, pinned(root, f"data/{i:02}.json", index["files"][f"{i:02}.json"])["events"][0])
            for i in calls]


def timeline(n, e):
    a = e["agent_a"]
    opened, width, polls = a["opened_ns"], e["width"], a["polls"]
    check(e["n"] == n and width == (2048 if n == 8192 else 2044)
          and e["mode"] == "decode" and opened == e["opened_ns"] and e["route"] == "agent_a"
          and a["first_ns"] <= e["signal_ns"] <= e["submit_ns"], "prompt was interrupted")
    check([(p["rows"], p["layer"]) for p in polls[:39]] ==
          [(width, k) for k in range(1, 40)], "changed first chunk")
    t = [0] + [p["at_ns"] - opened for p in polls[:39]]
    check(all(x < y for x, y in zip(t, t[1:])) and GRID[-1] < t[-1] < a["first_ns"] - opened,
          "missing coverage")
    return t


def queue95(t, subdivisions, lateness=0):
    """Illustrative nanoseconds. No GPU times or receipt timestamps are invented."""
    check(subdivisions in (1, 2, 3, 4) and 0 <= lateness <= 10**7 and GRID[-1]+lateness < t[-1],
          "out of coverage")
    cuts = []
    for start, end in zip(t, t[1:]):
        # For alternatives, credit one additional initial cut for the first K/V.
        count = subdivisions + int(start == 0 and subdivisions > 1)
        cuts.extend(start + (end - start) * j // count for j in range(1, count + 1))
    return sorted(cuts[bisect_left(cuts, due+lateness)] - due for due in GRID)[94]


def analyze(n):
    traces = []
    for i, event in inputs(n):
        t = timeline(n, event)
        traces.append(dict(index=i, first_ns=t[1], median_following_ns=median(
            y-x for x, y in zip(t[1:], t[2:])),
            illustrative_due_to_poll_ns={str(delay): [queue95(t, k, delay * 10**6)
                                                      for k in range(1, 5)] for delay in (0, 3, 5)}))
    return dict(seal=PINS[n][1], measured_trials=0, p95_qualified=False, traces=traces,
                median_of_trace_quantiles_ms={str(d): [
                    median(t["illustrative_due_to_poll_ns"][str(d)][k] for t in traces)/1e6
                    for k in range(4)] for d in (0, 3, 5)})


if __name__ == "__main__":
    print(json.dumps({str(n): analyze(n) for n in PINS}, sort_keys=True, allow_nan=False))
