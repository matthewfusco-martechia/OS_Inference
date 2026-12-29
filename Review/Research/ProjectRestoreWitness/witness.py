"""Additional offline guards for the three 32K restore actions. Run before CAP.verify_record."""
from math import isfinite


N = 32704
ROW = 46080
CAP = 192 << 20
HARD = 12 << 30
NS = 10**9
TOL = 1_000  # campaign.observe rounds its monotonic completion tick to microseconds.
JOBS = {5: ("save", ["seed"]), 6: ("stock", ["chat", "a", "b"]),
        9: ("fit-edited", ["chat", "a", "b", "replace-a"])}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def uint(value):
    require(type(value) is int and 0 <= value < 2**63, "integer witness field")
    return value


def tick(seconds):
    require(type(seconds) in (int, float) and isfinite(seconds) and 0 < seconds < 2**33,
            "sample seconds")
    return round(seconds * NS)


def sweeps(rec, elapsed, restored):
    trace, spans = rec["trace"], rec["sweep_ns"]
    samples, missed, exited = trace["samples"], trace["missed"], rec["exit_poll"]
    require(type(samples) is type(spans) is list and len(samples) == len(spans) >= 2,
            "sweep count")
    require(type(exited) is bool and type(missed) is list and len(missed) == int(exited)
            and uint(trace["attempted"]) == len(samples) + len(missed), "poll inventory")
    prior = 0
    ticks = []
    for sample, span in zip(samples, spans):
        require(type(span) is list and len(span) == 2, "sweep shape")
        start, end = map(uint, span)
        t = tick(sample["seconds"])
        require(prior < start < end < elapsed and start - TOL <= t <= end + TOL,
                "sweep time")
        ticks.append(t)
        prior = end
    require(uint(rec["phases"]["poll_ns"]) in ticks, "unobserved maximum")
    if exited:
        # A terminal miss can follow only a complete reply, written after phase 13.
        last = tick(missed[0])
        require(last + TOL >= restored and last > prior and -TOL <= elapsed - last < NS // 2,
                "exit poll")
        ticks.append(last)
    require(all(749_000_000 <= y - x <= 1_500_000_000 for x, y in zip([0] + ticks, ticks))
            and -TOL <= elapsed - ticks[-1] <= 1_500_000_000, "poll spacing")


def active_deltas(i):
    # Bytes relative to the initialized, idle reader. A mapped prefix stays charged
    # in the KV ledger even when its transient MLX views are gone.
    chat = 2560 * ROW
    if i == 5:
        return {0: 0, 1: 0, 4: 0, 7: chat}
    hit = 30660 if i == 6 else 16352
    public = ((hit + 511) // 512) * 512 * ROW
    tail = ((N + 64 - hit + 511) // 512) * 512 * ROW
    # All four public 32K cases have a 131,072-byte residual at 5 and 6.
    # That exceeds 4*N by 256 bytes. These counters do not identify its owner.
    paused = public + tail + 131072
    deltas = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: paused, 6: paused + chat,
              7: tail + chat, 8: tail + chat, 9: 2 * tail + chat}
    if i == 9:
        deltas.update({10: deltas[9], 11: deltas[9]})
    return deltas


def validate(rec, i):
    require(type(i) is int and i in JOBS, "unsupported service index")
    action, roles = JOBS[i]
    row = rec["row"]
    require(uint(row["size"]) == N and row["action"] == action and row["fit"] is (i == 9)
            and ("tile" not in row or i == 6) and ("chunk_marks" not in row or i == 9),
            "service action")
    elapsed, entry = uint(rec["elapsed_ns"]), uint(row["entry_offset_ns"])
    require(0 < entry < elapsed and rec["trace"]["elapsed_s"] == elapsed / NS, "process clock")
    marks = rec["phases"]["marks"]
    deltas = active_deltas(i)
    require(type(marks) is list and [uint(m["point"]) for m in marks] == [*deltas, 12, 13],
            "phase order")
    base, initial = uint(marks[0]["active"]), uint(marks[0]["limit"])
    require(base > 8 and (i == 5 or initial > CAP), "initial counters")
    when = {}
    peak = rss = 0
    for m in marks:
        k = m["point"]
        when[k] = uint(m["offset_ns"])
        expected = base + deltas[k] if k in deltas else 8
        require(uint(m["active"]) == expected, "active lifetime")
        require(uint(m["limit"]) == (initial if i == 5 or k in (0, 13) else CAP), "cache limit")
        require(max(expected, peak) <= uint(m["peak"]) < HARD and
                rss <= uint(m["rss_high"]) < HARD and m["rss_high"] > 0, "high water")
        peak, rss = m["peak"], m["rss_high"]
    require(marks[-3]["peak"] <= uint(row["peak_mlx_bytes"]) <= marks[-2]["peak"], "reply peak")
    turns = row["turns"]
    require(type(turns) is list and [t["role"] for t in turns] == roles, "turn order")

    def turn(t):
        start, end = entry + uint(t["start_ns"]), entry + uint(t["end_ns"])
        if t["role"] == "replace-a":
            require(t["status"] == "deferred" and t["ids"] == [] and
                    not {"first_ns", "last_ns", "usage"}.intersection(t), "replacement")
            return [start, end]
        require(t["status"] == "served", "expected service")
        return [start, entry + uint(t["first_ns"]), entry + uint(t["last_ns"]), end]

    sequence = [entry, when[0], when[1]]
    if i == 5:
        sequence += [when[4], *turn(turns[0]), when[7]]
    else:
        chat, a, b = map(turn, turns[:3])
        sequence += [when[2], when[3], when[4], a[0], when[5], *chat, when[6],
                     *a[1:], when[7], when[8], *b, when[9]]
        if i == 9:
            sequence += [when[10], *turn(turns[3]), when[11]]
    sequence += [entry + uint(row["done_ns"]), when[12], when[13], elapsed]
    require(all(x < y for x, y in zip(sequence, sequence[1:])), "service chronology")
    sweeps(rec, elapsed, when[13])


def witness(rec, i):
    """Check one augmented raw record. The caller still verifies parent and mode receipts."""
    try:
        validate(rec, i)
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError("invalid restore witness") from exc
    return True
