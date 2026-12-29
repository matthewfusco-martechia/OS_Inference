"""Read-only timing and MLX high-water cross-check after the primary 8K replay."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def load(path):
    check(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 2**20,
          "missing or invalid input")
    return path.read_bytes()


def canonical(raw):
    obj = json.loads(raw)
    check(type(obj) is dict and encode(obj) == raw, "expected one canonical object")
    return obj


def positive(x):
    return type(x) is int and x > 0


def clocks(event, ack_ns):
    """All times are relative to one launch. A new call starts with no previous peak."""
    retained = event["mode"] == "retained-chat"
    profile = event.get("profile") if retained else "background"
    check(positive(ack_ns) and event["n"] == 8192 and
          (profile in ("layer", "decode", "cancel-chat", "cancel-agent") if retained else
           event["mode"] == "background-release" and "profile" not in event), "unexpected scope")
    slots, counts, order = (0,1,2,2,0), (28,28,7,7,28), (0,1,2,3,4)
    if retained:
        slots, counts, order = (0,1,2,0,2), (28,28,64,8 if profile == "cancel-agent" else 28,
                                             4 if profile == "cancel-chat" else 7), (0,1,2,4,3)
        if profile != "cancel-agent":
            slots, counts, order = slots+(1,), counts+(28,), order+(5,)
    rows = event["turns"]
    check(type(rows) is list and len(rows) == len(slots), "incomplete turn sequence")
    for i, (slot, count, row) in enumerate(zip(slots, counts, rows, strict=True)):
        start, begin, first, visible, last, end = (row[k+"_ns"] for k in
            ("start", "begin", "first", "visible", "last", "end"))
        ticks = row["token_times_ns"]
        check(type(row["slot"]) is int and row["slot"] == slot and
              type(ticks) is list and type(row["ids"]) is list and
              len(ticks) == len(row["ids"]) == count, "callback inventory")
        check(all(positive(t) for t in [start, begin, first, visible, last, end, *ticks]) and
              start <= begin < first == ticks[0] and last == ticks[-1] <= end <= ack_ns and
              all(x < y for x,y in zip(ticks, ticks[1:])), "callback chronology")
        # All three registered answers begin with a plain, nonempty digit.
        # Turn.token sets visible synchronously before that callback returns.
        check(type(row["ids"][0]) is int and row["ids"][0] == (19 if slot == 2 else 17)
              and first <= visible <= ticks[1], "first visible outside first callback")
        if retained:
            cancelled = (profile == "cancel-agent" and i == 3) or (profile == "cancel-chat" and i == 4)
            check(row["status"] == ("cancelled" if cancelled else "committed") and
                  row["forced"] is (i == 2), "incorrect callback outcome")

    clock, release, released, end, audited = (event[k+"_ns"] for k in
        ("clock","release","released","end","audited"))
    boundary = 2 if retained else 3
    check(all(positive(t) for t in (clock,release,released,end,audited)) and
          clock == rows[0]["start_ns"] and
          all(rows[i]["end_ns"] < rows[i+1]["start_ns"] for i in range(boundary)) and
          rows[boundary]["end_ns"] < release < released < rows[boundary+1]["start_ns"] and
          rows[order[-1]]["end_ns"] == end < audited <= ack_ns, "release or audit order")
    if retained:
        parent, child = rows[3:5]
        q = event["interrupt"]
        n = 0 if profile == "layer" else 8
        offer, resume = q["offer_ns"], q["resume_ns"]
        check(type(q["ordinal"]) is int and q["ordinal"] == n and
              type(q["layer"]) is int and q["layer"] == int(n == 0) and positive(offer) and
              parent["begin_ns"] <= offer == child["start_ns"] and child["end_ns"] <= parent["end_ns"],
              "invalid nested interval")
        if n:
            check(parent["visible_ns"] <= parent["token_times_ns"][n-1] <= offer, "early offer")
        if profile == "cancel-agent":
            check(resume is None and parent["last_ns"] <= offer, "cancelled parent resumed")
        else:
            check(positive(resume) and child["end_ns"] <= resume < parent["token_times_ns"][n]
                  and parent["end_ns"] < rows[5]["start_ns"], "invalid continuation")
    # Turn.finish reads Memory.peakMemory after setting end_ns. Release and
    # Memory.clearCache() do not reset MLX's peak. Preserve known order on ties.
    peaks = [rows[i]["peak_mlx_bytes"] for i in order]
    check(all(positive(v) and v <= 48 << 30 for v in peaks) and
          all(a <= b for a,b in zip(peaks,peaks[1:])), "MLX peak decreased in completion order")
    return dict(profile=profile, completion_order=list(order), first_visible_checks=len(order),
                peak_mlx_bytes=peaks[-1], matched_ids=sum(counts), terminal_ns=audited)


def review(folder, meta, doc):
    """Use the original catalog metadata and successfully replayed primary report."""
    folder = Path(folder)
    kind, pin, stamp = (meta.get(k) for k in ("kind","pin","evidence"))
    check(kind in ("background","retained") and meta.get("stopped") is False and
          all(type(h) is str and re.fullmatch("[0-9a-f]{64}", h) and h != "0"*64 for h in (pin, stamp)),
          "complete external registration and evidence required")
    result = dict(doc)
    check(result.pop("stamp", None) == stamp == digest(encode(result)) and result["pin"] == pin,
          "primary replay stamp")
    check(folder.is_dir() and not folder.is_symlink() and
          {p.name for p in folder.iterdir()} - {"private.stderr"} ==
          {"started","plan.json","trace.json","events.jsonl"}, "incomplete launch")
    plan, trace, events = (load(folder/k) for k in ("plan.json","trace.json","events.jsonl"))
    check(digest(plan) == pin and load(folder/"started") == (pin+"\n").encode() and
          digest(trace) == result["trace_sha256"] and digest(events) == result["events_sha256"],
          "different launch or payload")
    plan, trace, event = map(canonical, (plan, trace, events))
    command = ["background-release"] if kind == "background" else ["retained-chat", result["profile"]]
    check(plan["command"] == trace["trace"]["command"] == command and
          trace["pin"] == pin and event["mode"] == command[0] and
          plan["binary"] == trace["trace"]["binary_sha256"] and
          positive(trace["elapsed_ns"]) and positive(trace["ack_ns"]) and
          trace["ack_ns"] < trace["elapsed_ns"], "wrong process")
    checked = clocks(event, trace["ack_ns"])
    check((kind == "background" or checked["profile"] == plan["profile"] == result["profile"]) and
          all(type(result[k]) is int and result[k] == checked[k]
              for k in ("matched_ids","peak_mlx_bytes","terminal_ns")) and
          type(result["contract_verified"]) is bool and
          result["timing_eligible"] is False and result["release_qualified"] is False,
          "inconsistent checked report")
    return dict(checked, primary_contract_verified=result["contract_verified"],
                timing_eligible=False, release_qualified=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--kind", required=True, choices=("background","retained"))
    p.add_argument("--pin", required=True)
    p.add_argument("--stamp", required=True)
    p.add_argument("--verified", required=True, type=Path)
    a = p.parse_args()
    try:
        summary = review(a.folder, dict(kind=a.kind,pin=a.pin,evidence=a.stamp,stopped=False),
                         json.loads(load(a.verified)))
        print(json.dumps(summary, sort_keys=True))
    except (ValueError, TypeError, KeyError, OSError, IndexError):
        raise SystemExit("Inconsistent release record or missing primary receipt") from None
