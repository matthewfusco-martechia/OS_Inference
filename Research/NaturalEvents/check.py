"""Check authenticated natural-completion events after the primary replay. No I/O."""

from hashlib import sha256
import json
import re


def need(ok, label):
    if not ok:
        raise ValueError(label)


def sha(raw):
    return sha256(raw).hexdigest()


def exact(left, right):
    # Parsed JSON only. In particular False is never a successful process exit.
    def encode(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)
    return encode(left) == encode(right)


def pair(values):
    need(type(values) is list and len(values) == 2
         and all(type(n) is int and n >= 0 for n in values), "counter pair")


def reserve(value):
    return type(value) is int and 32 <= value <= 100


def admission(event, counters):
    cpu, gpu = event["cpu"], event["gpu"]
    pair(cpu)
    need(all(65 <= n <= 100 for n in cpu) and type(gpu) is int and 0 <= gpu <= 15
         and exact(event, dict(cpu=cpu, gpu=gpu, before=counters, after=counters, causes=[])),
         "load admission")
    return gpu


def window(record, raw, counters):
    keys = {"start", "end", "window", "before", "after", "load", "load_sha", "swaps"}
    need(type(record) is dict and set(record) == keys, "window fields")
    need(type(raw) is bytes and 0 < len(raw) <= 16384 and record["load_sha"] == sha(raw),
         "window digest")
    tag = re.fullmatch(r"load-02-([1-9][0-9]{0,21})\.ndjson", record["load"])
    start, end = record["start"], record["end"]
    need(tag and type(start) is type(end) is int and 0 < start < int(tag[1]) < end
         and exact(record["swaps"], counters), "window identity")
    for key in ("before", "after"):
        snapshot = record[key]
        need(type(snapshot) is dict and set(snapshot) == {"charge", "free"}
             and all(map(reserve, snapshot.values())), "window reserve")

    rows = [json.loads(line) for line in raw.splitlines()]
    need(len(rows) == 9 and raw == b"".join((json.dumps(r) + "\n").encode() for r in rows),
         "window records")
    anchor = dict(initial=counters, observed=counters)
    need(all(exact(r, anchor) for r in rows[::2]), "window paging")
    readings = [admission(row, counters) for row in rows[1::2]]
    summary = record["window"]
    ticks, elapsed = summary["samples_ns"], summary["elapsed_ns"]
    need(type(elapsed) is int and 7_500_000_000 <= elapsed <= min(30_000_000_000, end - start)
         and type(ticks) is list and len(ticks) == 4 and all(type(t) is int for t in ticks)
         and all(1_800_000_000 <= y - x <= 8_000_000_000 for x, y in zip([0] + ticks, ticks))
         and 0 <= elapsed - ticks[-1] <= 3_000_000_000, "window clocks")
    need(exact(summary, dict(phase="before_registration_or_launch", gpu_busy_pct=readings,
                             elapsed_ns=elapsed, samples_ns=ticks, swaps_unchanged=True,
                             attempt_started=False)), "window summary")


def check(events, trace, stdout, terminal, *, load_bytes, control_key):
    """Use the reviewed producer's control key and independently retained load bytes."""
    try:
        _verify(events, trace, stdout, terminal, load_bytes, control_key)
    except (KeyError, TypeError, OverflowError, IndexError, RecursionError) as exc:
        raise ValueError("invalid event structure") from exc
    return dict(checked=True, launch_allowed=False, credit=False)


def _verify(events, trace, stdout, terminal, load_bytes, control_key):
    need(type(terminal) is str and re.fullmatch(r"[a-f0-9]{64}", terminal), "terminal digest")
    need(control_key in ("control09", "control52") and type(events) is list
         and 0 < len(events) <= 4096 and all(type(row) is dict for row in events)
         and type(stdout) is bytes and 0 < len(stdout) <= 8 << 20, "scope")
    index = 0

    def take():
        nonlocal index
        need(index < len(events), "missing event")
        index += 1
        return events[index - 1]

    def one(key):
        row = take()
        need(set(row) == {key}, "expected " + key)
        return row[key]

    def expect(key, value):
        need(exact(one(key), value), "changed " + key)

    def power():
        expect("swaps", counters)
        need(reserve(one("supply")), "power")

    counters = one("swaps")
    pair(counters)
    window(one(control_key), load_bytes, counters)
    power()
    expect("load", trace["before"])
    power()
    measured = take()
    admission(measured, counters)
    need(exact(dict(cpu_idle_pct=measured["cpu"], gpu_busy_pct=measured["gpu"]),
               trace["before"]), "last load")
    need(reserve(one("reserve")), "prelaunch reserve")
    power()

    samples = trace["samples"]
    need(type(samples) is list and len(samples) >= 2, "startup")
    previous = 0
    for sample in samples:
        power()
        seconds = one("footprint")["seconds"]
        tick = sample["ns"]
        need(type(tick) is int and type(seconds) in (float, int) and 0 < seconds <= 360
             and round(seconds * 1e9) == tick and 0 < tick - previous <= 1_500_000_000,
             "sample order")
        previous = tick

    # After a wait timeout the guard can find the child already exiting.
    if index < len(events) and "swaps" in events[index]:
        power()
    need(exact(take(), dict(point="direct_exit", exit=0, primary=None)), "direct exit")
    need(exact(take(), dict(raw_sha256=sha(stdout), raw_bytes=len(stdout),
                            terminated=stdout.endswith(b"\n"))), "custody bytes")
    need(exact(take(), dict(point="before_group_check", exit=0, primary=None)), "group check")
    need(exact(take(), dict(exit=0, reaped=True)), "child reap")
    power()
    expect("stdout", sha(stdout))
    power()
    need(reserve(one("reserve")), "postflight reserve")
    expect("terminal", terminal)
    need(index == len(events), "trailing events")
