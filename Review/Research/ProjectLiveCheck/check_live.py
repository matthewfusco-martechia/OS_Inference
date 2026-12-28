"""Replay the nine live rows against the three pinned isolated originals.

This checks event ordering and state integrity. The deterministic external
rendezvous adds overhead and is deliberately unsuitable for latency claims.
"""
import argparse
import hashlib
import json
from pathlib import Path


PINS = (
    "6bccc1973b2a4fca342502b688cfcd3403b84baeaec6cc245c40462b2f637dd2",
    "bc49494dd3f357249c35d621fbbbfa84456ff4bf89fe8b3437fc4c59ccaa0720",
    "1daeecb37c309124b4e39d46b28dde90d9eeacc8739ca0f4d8ae3bed2755c3c3",
)
# phase, slot, agent result/count, private result/count, extra external action
STEPS = (
    ("seed", 0, "served", 64, "served", 64, None),
    ("cancel_foreground", 1, "served", 64, "cancelled", 4, "cancel_chat"),
    ("consumer_error", 0, "served", 64, "failed", 4, None),
    ("cancel_paused", 1, "cancelled", 0, "served", 64, "cancel_agent"),
    ("revoke_background", 0, "denied", 4, "served", 64, "revoke_agent"),
    ("revoke_before_publish", 1, "denied", 8, "served", 64, "revoke_at_gate"),
    ("revoke_foreground", 0, "served", 64, "denied", 4, "revoke_chat"),
    ("retry", 1, "served", 64, "served", 64, None),
    ("close", 0, "denied", 0, "denied", 4, "close"),
)
ROW = 46080
PUBLIC = 6144 * ROW
TAIL = 2560 * ROW
TICKET = 512 * ROW
KEYS = "schema run sequence phase owner_denied clock_ns end_ns audited_ns resume_ns before after agent chat polls actions callback_failure_ns denied_slots peak_mlx_bytes"
JOB = "slot prompt_sha256 limit status received_ns begin_ns end_ns gate_ns return_ns ids token_times_ns admission reused active_tokens allocated_bytes cache_sha256"


def demand(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    demand(len(pairs) == len(dict(pairs)), "duplicate key")
    return dict(pairs)


def exact(actual, expected, reason):
    def canonical(x):
        return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))
    demand(canonical(actual) == canonical(expected), reason)


def keys(row, names):
    demand(type(row) is dict and set(row) == set(names.split()), "unexpected keys")


def timeline(*times, strict=False):
    demand(all(type(t) is int and t > 0 for t in times), "invalid timestamp")
    demand(all((a < b if strict else a <= b) for a, b in zip(times, times[1:])), "event order")


def references(folder):
    result = []
    for i, name in enumerate(("agent_a", "agent_b", "chat_short")):
        raw = (folder / f"{i:02}.json").read_bytes()
        demand(hashlib.sha256(raw).hexdigest() == PINS[i], "wrong independent control")
        doc = json.loads(raw, object_pairs_hook=unique)
        event, = doc["events"]
        demand(event["case"] == name and event["slot"] == i and event["forced"] is True and
               event["reused"] == 0 and len(event["ids"]) == 64, "not a forced fresh reference")
        result.append(event)
    return result


def ledger(i, chat):
    held = 0 if i == 0 else PUBLIC + TICKET + TAIL * (1 if i == 1 else 2)
    paused = (TAIL + (PUBLIC if i == 0 else 0)) if chat else 0
    held += paused
    create = i == 0 and not chat
    candidate = PUBLIC if create else 0
    chunk = 2048 * ROW if create else 0
    tail = TICKET if chat else TAIL
    extra = candidate + max(tail, chunk)
    return dict(held=held, paused=paused, candidate=candidate, tail=tail, chunk=chunk,
                extra=extra, peak=held + extra, required=held + extra + (0 if chat else TAIL),
                limit=2560 << 20, reserve=TAIL, shared_rows=0 if chat else 6144,
                page=16384, accepted=1)


def check_job(row, i, ref, slot, status, count):
    keys(row, JOB)
    chat = slot == 2
    expected = dict(slot=slot, prompt_sha256=ref["prompt_sha256"], status=status,
                    limit=8 if i == 5 and not chat else 64, ids=ref["ids"][:count],
                    admission=ledger(i, chat), active_tokens=None, allocated_bytes=None,
                    cache_sha256=None, reused=None)
    if status == "served":
        allocated = (TICKET + (0 if chat else PUBLIC + TAIL)) if i == 0 else PUBLIC + 2 * TAIL + TICKET
        expected.update(active_tokens=ref["active_tokens"], cache_sha256=ref["cache_sha256"],
                        allocated_bytes=allocated, reused=0 if i == 0 or chat else 6144)
    exact({k: row[k] for k in expected}, expected, "wrong result, active KV or admission")
    ts = row["token_times_ns"]
    demand(type(ts) is list and len(ts) == count, "missing callback")
    timeline(*ts, strict=True)
    gate = status == "served" or (not chat and i == 5)
    demand((row["gate_ns"] is not None) == gate, "wrong publication check")
    timeline(row["received_ns"], row["begin_ns"], *ts,
             *([row["gate_ns"]] if gate else []), row["end_ns"], row["return_ns"])


def check_interruption(row, i, extra):
    a, c, polls, actions = row["agent"], row["chat"], row["polls"], row["actions"]
    late = i == 7
    expected = ["submit", "full", "closed"] + ([extra] if extra else [])
    demand(type(actions) is list and len(actions) == len(expected), "external action count")
    previous = a["begin_ns"]
    for item, label in zip(actions, expected):
        keys(item, "event external start_ns end_ns")
        demand(item["event"] == label and item["external"] is True, "missing external notification")
        timeline(previous, item["start_ns"], item["end_ns"])
        previous = item["end_ns"]
    timeline(previous, row["end_ns"])
    demand(type(polls) is list and len(polls) == (40 if late else 2), "poll count")
    for k, event in enumerate(polls):
        keys(event, "rows layer at_ns")
        geometry = (8192, 0) if k == 39 else (2048 if i == 0 else 8191, k + 1)
        exact((event["rows"], event["layer"]), geometry, "invalid synchronized boundary")
    timeline(a["begin_ns"], *(e["at_ns"] for e in polls), strict=True)
    timeline(actions[0]["start_ns"], c["received_ns"], actions[0]["end_ns"])
    demand(polls[-1]["at_ns"] == c["begin_ns"], "missed next available service")
    timeline(actions[1]["end_ns"], c["begin_ns"], actions[2]["start_ns"], actions[2]["end_ns"],
             c["token_times_ns"][0])
    timeline(c["return_ns"], row["resume_ns"], a["return_ns"], row["end_ns"])
    if late:
        timeline(polls[-2]["at_ns"], a["token_times_ns"][0], a["token_times_ns"][3],
                 actions[0]["start_ns"], actions[1]["end_ns"], a["token_times_ns"][4],
                 a["token_times_ns"][-1], c["begin_ns"])
        timeline(row["resume_ns"], a["gate_ns"])
    else:
        timeline(polls[0]["at_ns"], actions[0]["start_ns"])
        if a["ids"]:
            timeline(row["resume_ns"], a["token_times_ns"][0])
    if extra:
        start, end = actions[-1]["start_ns"], actions[-1]["end_ns"]
        when = a["gate_ns"] if i == 5 else (a if i == 4 else c)["token_times_ns"][3]
        timeline(when, start, end)
        for job in (a, c):
            if job["status"] != "served":
                timeline(start, job["end_ns"], end, job["return_ns"])
        if i == 3:
            timeline(end, c["token_times_ns"][4])
    if i == 2:
        timeline(c["token_times_ns"][-1], row["callback_failure_ns"], c["end_ns"])
    else:
        demand(row["callback_failure_ns"] is None, "unexpected consumer failure")


def verify(rows, refs, label=None):
    demand(len(rows) == len(STEPS), "incomplete proof")
    previous, final, high = 1, {}, 0
    for i, (phase, slot, a_status, a_count, c_status, c_count, extra) in enumerate(STEPS):
        row = rows[i]
        keys(row, KEYS)
        exact([row["schema"], row["phase"], row["sequence"], row["owner_denied"]], [1, phase, i, True],
              "wrong registration")
        demand(type(row["run"]) is str and 1 <= len(row["run"]) <= 64 and
               all(c.isascii() and (c.isalnum() or c in "_-") for c in row["run"]) and
               row["run"] == (label if label is not None else rows[0]["run"]), "run mismatch")
        exact(row["denied_slots"], {4: [0], 5: [1], 6: [2], 8: [0, 1, 2]}.get(i, []), "grant bypass")
        check_job(row["agent"], i, refs[slot], slot, a_status, a_count)
        check_job(row["chat"], i, refs[2], 2, c_status, c_count)
        check_interruption(row, i, extra)
        timeline(previous, row["clock_ns"], row["agent"]["received_ns"], row["end_ns"], row["audited_ns"])
        previous = row["audited_ns"]
        exact(row["before"], final, "committed state changed between requests")
        for index, status in [(slot, a_status), (2, c_status)]:
            if status == "served":
                final[str(index)] = {k: refs[index][k] for k in ("active_tokens", "cache_sha256")}
        exact(row["after"], final, "uncommitted state published or lost")
        demand(type(row["peak_mlx_bytes"]) is int and row["peak_mlx_bytes"] >= high and
               row["peak_mlx_bytes"] > 0, "invalid cumulative MLX peak")
        high = row["peak_mlx_bytes"]
    return dict(status="verified", rows=len(rows), committed_slots=len(final),
                attempted_jobs=2 * len(rows), delivered_ids=sum(len(r[j]["ids"]) for r in rows for j in ("chat", "agent")),
                peak_mlx_bytes=high, peak_required_kv_bytes=max(r[j]["admission"]["required"]
                                                              for r in rows for j in ("chat", "agent")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--refs", required=True, type=Path)
    p.add_argument("--run")
    p.add_argument("--ack", action="store_true", help="Require the raw final ready line")
    args = p.parse_args()
    raw = args.trace.read_bytes()
    lines = raw.splitlines()
    if args.ack:
        demand(lines and lines.pop() == b"ready", "missing final receipt")
    rows = [json.loads(line, object_pairs_hook=unique) for line in lines]
    summary = verify(rows, references(args.refs), args.run)
    summary["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
